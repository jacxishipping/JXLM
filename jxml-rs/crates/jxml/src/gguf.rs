//! GGUF container reader.
//!
//! GGUF layout (all little-endian):
//!   magic "GGUF" (u32), version (u32), tensor_count (u64), metadata_kv_count (u64)
//!   metadata_kv_count x { key: gguf_string, value_type: u32, value }
//!   tensor_count x { name: gguf_string, n_dims: u32, dims: u64[n_dims],
//!                    ggml_type: u32, offset: u64 }
//!   padding to alignment (general.alignment, default 32)
//!   tensor data, each tensor at data_start + offset

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xs = 16,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        use GgmlType::*;
        Some(match v {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => Iq1M,
            30 => Bf16,
            _ => return None,
        })
    }

    /// Number of weights in one storage block.
    pub fn block_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | I8 | I16 | I32 | I64 | F64 | Bf16 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | Iq4Nl | Iq4Xs => 32,
            _ => 256,
        }
    }

    /// Bytes one storage block occupies.
    pub fn type_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | I32 => 4,
            F16 | I16 | Bf16 => 2,
            F64 | I64 => 8,
            I8 => 1,
            Q4_0 => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q8_1 => 36,
            Q2K => 84,
            Q3K => 110,
            Q4K => 144,
            Q5K => 176,
            Q6K => 210,
            Q8K => 292,
            Iq2Xs => 74,
            Iq3Xxs => 98,
            Iq1S => 50,
            Iq4Nl => 18,
            Iq3S => 110,
            Iq2S => 82,
            Iq4Xs => 136,
            Iq1M => 56,
        }
    }

    /// Bytes for `n` weights of this type.
    pub fn row_bytes(self, n: usize) -> usize {
        (n / self.block_size()) * self.type_size()
    }
}

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U8(v) => Some(*v as u64),
            MetaValue::U16(v) => Some(*v as u64),
            MetaValue::U32(v) => Some(*v as u64),
            MetaValue::U64(v) => Some(*v),
            MetaValue::I32(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetaValue::F32(v) => Some(*v),
            MetaValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn nelements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn row_size_bytes(&self) -> usize {
        match self.dims.first() {
            Some(&n) => self.ggml_type.row_bytes(n as usize),
            None => 0,
        }
    }

    pub fn nbytes(&self) -> u64 {
        let row = self.row_size_bytes() as u64;
        match self.dims.len() {
            0 => 0,
            1 => row,
            _ => row * self.dims[1..].iter().product::<u64>(),
        }
    }
}

pub struct GgufFile {
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: usize,
    pub data_start: u64,
    path: PathBuf,
}

/// BufReader that counts the bytes it has consumed, so the data section
/// offset can be computed without seeking the underlying file.
struct CountingReader<R> {
    inner: R,
    consumed: u64,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.consumed += n as u64;
        Ok(n)
    }
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let mut len = [0u8; 8];
    r.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    // Guard against garbage lengths in a corrupt/hostile file.
    if len > 1 << 30 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string too long",
        ));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_meta_value<R: Read>(r: &mut R, ty: u32) -> io::Result<MetaValue> {
    macro_rules! scalar {
        ($t:ty, $variant:ident) => {{
            let mut b = [0u8; std::mem::size_of::<$t>()];
            r.read_exact(&mut b)?;
            Ok(MetaValue::$variant(<$t>::from_le_bytes(b)))
        }};
    }
    match ty {
        0 => scalar!(u8, U8),
        1 => scalar!(i8, I8),
        2 => scalar!(u16, U16),
        3 => scalar!(i16, I16),
        4 => scalar!(u32, U32),
        5 => scalar!(i32, I32),
        6 => scalar!(f32, F32),
        7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(MetaValue::Bool(b[0] != 0))
        }
        8 => Ok(MetaValue::String(read_string(r)?)),
        9 => {
            let mut ab = [0u8; 12];
            r.read_exact(&mut ab)?;
            let ety = u32::from_le_bytes(ab[0..4].try_into().unwrap());
            let count = u64::from_le_bytes(ab[4..12].try_into().unwrap());
            if count > 1 << 28 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "array too long"));
            }
            let mut v = Vec::with_capacity(count.min(4096) as usize);
            for _ in 0..count {
                v.push(read_meta_value(r, ety)?);
            }
            Ok(MetaValue::Array(v))
        }
        10 => scalar!(u64, U64),
        11 => scalar!(i64, I64),
        12 => scalar!(f64, F64),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown metadata value type {ty}"),
        )),
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mut r = CountingReader {
            inner: BufReader::new(file),
            consumed: 0,
        };

        let mut hdr = [0u8; 4];
        r.read_exact(&mut hdr)?;
        if &hdr != b"GGUF" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a GGUF file (bad magic)",
            ));
        }
        let mut version = [0u8; 4];
        r.read_exact(&mut version)?;
        let version = u32::from_le_bytes(version);
        if !(2..=3).contains(&version) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version}"),
            ));
        }
        let mut n = [0u8; 8];
        r.read_exact(&mut n)?;
        let tensor_count = u64::from_le_bytes(n);
        r.read_exact(&mut n)?;
        let kv_count = u64::from_le_bytes(n);

        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = read_string(&mut r)?;
            let mut tb = [0u8; 4];
            r.read_exact(&mut tb)?;
            let ty = u32::from_le_bytes(tb);
            let value = read_meta_value(&mut r, ty)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(1 << 20) as usize);
        for _ in 0..tensor_count {
            let name = read_string(&mut r)?;
            let mut nb = [0u8; 4];
            r.read_exact(&mut nb)?;
            let n_dims = u32::from_le_bytes(nb) as usize;
            if n_dims > 8 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many dims"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                r.read_exact(&mut n)?;
                dims.push(u64::from_le_bytes(n));
            }
            r.read_exact(&mut nb)?;
            let ty = u32::from_le_bytes(nb);
            let ggml_type = GgmlType::from_u32(ty).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown ggml type {ty}"),
                )
            })?;
            r.read_exact(&mut n)?;
            let offset = u64::from_le_bytes(n);
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad alignment {alignment}"),
            ));
        }

        let data_start = r.consumed.div_ceil(alignment as u64) * alignment as u64;

        Ok(Self {
            metadata,
            tensors,
            alignment,
            data_start,
            path,
        })
    }

    pub fn get_meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn read_tensor_raw(&self, name: &str) -> io::Result<(TensorInfo, Vec<u8>)> {
        let info = self
            .tensor(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("tensor {name}")))?
            .clone();
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_start + info.offset))?;
        let mut buf = vec![0u8; info.nbytes() as usize];
        f.read_exact(&mut buf)?;
        Ok((info, buf))
    }
}
