//! On-demand expert weights: positioned reads from the GGUF file into a
//! bounded LRU cache.
//!
//! A mixture-of-experts layer touches only a few of its experts per token, so
//! the expert tensors do not have to stay resident. Each expert plane is read
//! from disk when it is needed and cached until the byte budget is exceeded.
//! Cached entries are handed out as `Arc<QMat>`, so a plane still in use by a
//! forward pass stays alive even if it is evicted meanwhile.

use crate::gguf::GgmlType;
use crate::model::QMat;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Which expert tensor a plane belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertKind {
    Gate,
    Up,
    Down,
}

/// Identifies one expert weight plane in the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: usize,
    pub kind: ExpertKind,
    pub expert: usize,
}

/// Location and shape of one expert plane inside the GGUF file.
#[derive(Debug, Clone, Copy)]
pub struct PlaneLoc {
    /// absolute byte offset of the plane in the file
    pub offset: u64,
    pub rows: usize,
    pub cols: usize,
    pub ty: GgmlType,
    pub row_bytes: usize,
}

impl PlaneLoc {
    pub fn nbytes(&self) -> usize {
        self.row_bytes * self.rows
    }
}

/// A handle to one expert plane: where it is and how to fetch it.
#[derive(Clone)]
pub struct ExpertRef {
    store: Arc<ExpertStore>,
    key: ExpertKey,
    loc: PlaneLoc,
}

impl ExpertRef {
    pub fn new(store: Arc<ExpertStore>, key: ExpertKey, loc: PlaneLoc) -> Self {
        Self { store, key, loc }
    }

    pub fn rows(&self) -> usize {
        self.loc.rows
    }

    pub fn cols(&self) -> usize {
        self.loc.cols
    }

    pub fn acquire(&self) -> io::Result<Arc<QMat>> {
        self.store.get(self.key, self.loc)
    }
}

/// A snapshot of the streaming counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub evictions: u64,
    pub cached_entries: usize,
    pub cached_bytes: usize,
}

impl fmt::Display for ExpertStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "experts: {} hits, {} misses, {:.1} MiB read, {} evictions, \
             {} planes cached ({:.1} MiB)",
            self.hits,
            self.misses,
            self.bytes_read as f64 / (1024.0 * 1024.0),
            self.evictions,
            self.cached_entries,
            self.cached_bytes as f64 / (1024.0 * 1024.0),
        )
    }
}

struct Entry {
    mat: Arc<QMat>,
    bytes: usize,
    tick: u64,
}

/// LRU over expert planes, bounded by a byte budget.
///
/// `order` is append-only: every access appends the key with its new tick and
/// an entry is only evicted from the front when that tick is still current, so
/// stale duplicates are skipped. It is compacted when it outgrows the map.
struct Cache {
    map: HashMap<ExpertKey, Entry>,
    order: VecDeque<(ExpertKey, u64)>,
    used: usize,
    tick: u64,
    budget: usize,
}

impl Cache {
    fn new(budget: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            used: 0,
            tick: 0,
            budget,
        }
    }

    fn touch(&mut self, key: ExpertKey) -> Option<Arc<QMat>> {
        self.tick += 1;
        let tick = self.tick;
        let mat = {
            let e = self.map.get_mut(&key)?;
            e.tick = tick;
            e.mat.clone()
        };
        self.order.push_back((key, tick));
        self.compact();
        Some(mat)
    }

    /// Admit a plane, evicting as needed. Returns the eviction count.
    fn insert(&mut self, key: ExpertKey, mat: Arc<QMat>, bytes: usize) -> u64 {
        let evicted = self.evict_until(bytes);
        self.tick += 1;
        let tick = self.tick;
        if let Some(old) = self.map.insert(key, Entry { mat, bytes, tick }) {
            self.used -= old.bytes;
        }
        self.used += bytes;
        self.order.push_back((key, tick));
        self.compact();
        evicted
    }

    /// Evict least recently used entries until `incoming` more bytes fit.
    /// A plane larger than the whole budget is still admitted.
    fn evict_until(&mut self, incoming: usize) -> u64 {
        let mut n = 0;
        while self.used + incoming > self.budget {
            let Some((k, t)) = self.order.pop_front() else {
                break;
            };
            if self.map.get(&k).is_none_or(|e| e.tick != t) {
                continue;
            }
            let e = self.map.remove(&k).unwrap();
            self.used -= e.bytes;
            n += 1;
        }
        n
    }

    fn compact(&mut self) {
        if self.order.len() <= 2 * self.map.len() + 64 {
            return;
        }
        let mut live: Vec<(ExpertKey, u64)> = self.map.iter().map(|(k, e)| (*k, e.tick)).collect();
        live.sort_unstable_by_key(|&(_, t)| t);
        self.order = live.into();
    }
}

/// Streams expert planes out of a GGUF file, caching them by byte budget.
pub struct ExpertStore {
    file: File,
    cache: Mutex<Cache>,
    hits: AtomicU64,
    misses: AtomicU64,
    bytes_read: AtomicU64,
    evictions: AtomicU64,
}

impl ExpertStore {
    /// Open `path` as the backing file, caching at most `cache_mb` MiB.
    pub fn open(path: impl AsRef<Path>, cache_mb: usize) -> io::Result<Self> {
        Ok(Self {
            file: File::open(path)?,
            cache: Mutex::new(Cache::new(cache_mb.saturating_mul(1024 * 1024))),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        })
    }

    /// Fetch one expert plane, from the cache when possible.
    pub fn get(&self, key: ExpertKey, loc: PlaneLoc) -> io::Result<Arc<QMat>> {
        {
            let mut c = self.cache.lock().unwrap();
            if let Some(mat) = c.touch(key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(mat);
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut data = vec![0u8; loc.nbytes()];
        pread(&self.file, &mut data, loc.offset)?;
        self.bytes_read
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        let mat = Arc::new(QMat::new(loc.rows, loc.cols, loc.ty, data));
        let evicted = self
            .cache
            .lock()
            .unwrap()
            .insert(key, mat.clone(), loc.nbytes());
        self.evictions.fetch_add(evicted, Ordering::Relaxed);
        Ok(mat)
    }

    pub fn stats(&self) -> ExpertStats {
        let c = self.cache.lock().unwrap();
        ExpertStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            cached_entries: c.map.len(),
            cached_bytes: c.used,
        }
    }
}

/// Fill `buf` from `offset` without moving the file's shared cursor.
#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    let mut at = offset;
    while done < buf.len() {
        let n = f.seek_read(&mut buf[done..], at)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read from expert store",
            ));
        }
        done += n;
        at += n as u64;
    }
    Ok(())
}

/// Fill `buf` from `offset` without moving the file's shared cursor.
#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0;
    let mut at = offset;
    while done < buf.len() {
        let n = f.read_at(&mut buf[done..], at)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read from expert store",
            ));
        }
        done += n;
        at += n as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(expert: usize) -> ExpertKey {
        ExpertKey {
            layer: 0,
            kind: ExpertKind::Gate,
            expert,
        }
    }

    fn mat() -> Arc<QMat> {
        Arc::new(QMat::new(1, 1, GgmlType::F32, vec![0u8; 4]))
    }

    const PLANE: usize = 100;

    #[test]
    fn evicts_least_recently_used() {
        let mut c = Cache::new(PLANE * 2);
        for e in 0..2 {
            c.insert(key(e), mat(), PLANE);
        }
        // 0 is now the most recent, 1 the least.
        assert!(c.touch(key(0)).is_some());
        assert_eq!(c.insert(key(2), mat(), PLANE), 1);
        assert!(c.touch(key(0)).is_some());
        assert!(c.touch(key(1)).is_none());
        assert!(c.touch(key(2)).is_some());
        assert_eq!(c.used, PLANE * 2);
    }

    #[test]
    fn hit_does_not_grow_the_cache() {
        let mut c = Cache::new(PLANE);
        c.insert(key(0), mat(), PLANE);
        for _ in 0..3 {
            assert!(c.touch(key(0)).is_some());
        }
        assert_eq!(c.map.len(), 1);
        assert_eq!(c.used, PLANE);
    }

    #[test]
    fn plane_larger_than_budget_is_admitted() {
        let mut c = Cache::new(PLANE);
        c.insert(key(0), mat(), PLANE * 3);
        assert_eq!(c.map.len(), 1);
        assert_eq!(c.used, PLANE * 3);
    }
}
