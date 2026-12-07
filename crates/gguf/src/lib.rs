use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" little-endian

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
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    Unknown = 999,
}

impl From<u32> for GgmlType {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            _ => Self::Unknown,
        }
    }
}

impl GgmlType {
    /// Returns (block_elements, block_bytes)
    pub fn block_info(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) => Some(*v as u32),
            Self::U64(v) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_string_array(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    if let Self::String(s) = item {
                        out.push(s.clone());
                    } else {
                        return None;
                    }
                }
                Some(out)
            }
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
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product::<u64>() as usize
    }

    pub fn byte_size(&self) -> Option<usize> {
        let (block_elems, block_bytes) = self.ggml_type.block_info()?;
        let n = self.num_elements();
        Some((n / block_elems) * block_bytes)
    }
}

pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("Unexpected EOF at offset {} (need {} bytes)", self.pos, n);
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }
    fn read_u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn read_i8(&mut self) -> Result<i8> { Ok(self.read_u8()? as i8) }
    fn read_u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn read_i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn read_u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn read_f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn read_value(&mut self, vtype: u32) -> Result<MetadataValue> {
        Ok(match vtype {
            0 => MetadataValue::U8(self.read_u8()?),
            1 => MetadataValue::I8(self.read_i8()?),
            2 => MetadataValue::U16(self.read_u16()?),
            3 => MetadataValue::I16(self.read_i16()?),
            4 => MetadataValue::U32(self.read_u32()?),
            5 => MetadataValue::I32(self.read_i32()?),
            6 => MetadataValue::F32(self.read_f32()?),
            7 => MetadataValue::Bool(self.read_u8()? != 0),
            8 => MetadataValue::String(self.read_string()?),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(len.min(1_000_000));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type)?);
                }
                MetadataValue::Array(arr)
            }
            10 => MetadataValue::U64(self.read_u64()?),
            11 => MetadataValue::I64(self.read_i64()?),
            12 => MetadataValue::F64(self.read_f64()?),
            other => bail!("Unsupported GGUF metadata value type: {}", other),
        })
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("Failed to open GGUF file: {}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file)? };

        let mut cur = Cursor::new(&mmap);
        let magic = cur.read_u32()?;
        if magic != GGUF_MAGIC {
            bail!("Invalid GGUF magic: 0x{:08x}", magic);
        }
        let version = cur.read_u32()?;
        if version < 2 || version > 3 {
            bail!("Unsupported GGUF version: {}", version);
        }
        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = GgmlType::from(cur.read_u32()?);
            let offset = cur.read_u64()?;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as usize;
        let data_offset = (cur.pos + alignment - 1) & !(alignment - 1);

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            tensor_order,
            data_offset,
        })
    }

    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("Tensor not found: {}", name))?;
        let byte_size = info
            .byte_size()
            .with_context(|| format!("Unknown byte size for tensor {} ({:?})", name, info.ggml_type))?;
        let start = self.data_offset + info.offset as usize;
        let end = start + byte_size;
        if end > self.mmap.len() {
            bail!("Tensor {} out of bounds ({}..{} > {})", name, start, end, self.mmap.len());
        }
        Ok(&self.mmap[start..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inspect_next3_pro() {
        let Some(home) = std::env::home_dir() else {
            return;
        };
        let path = home.join("Downloads").join("Next-3-Pro-Q4_K_M.gguf");
        if !path.exists() {
            println!("Skipping: {} not found", path.display());
            return;
        }
        let gguf = GgufFile::open(path).expect("Failed to open Next-3-Pro GGUF");
        println!("GGUF v{}, tensors: {}, data_offset: {}", gguf.version, gguf.tensors.len(), gguf.data_offset);

        let mut keys: Vec<_> = gguf.metadata.keys().collect();
        keys.sort();
        for k in keys {
            if k.starts_with("tokenizer.ggml.tokens") || k.starts_with("tokenizer.ggml.merges") || k.starts_with("tokenizer.ggml.token_type") {
                continue;
            }
            println!("  META {}: {:?}", k, gguf.metadata.get(k).unwrap());
        }

        println!("--- blk.3 (Full Attention) Tensors ---");
        for name in gguf.tensor_order.iter().filter(|n| n.starts_with("blk.3.") || n.starts_with("blk.64.")) {
            let t = &gguf.tensors[name];
            println!("  TENSOR {} : {:?} {:?} (bytes={:?})", t.name, t.dims, t.ggml_type, t.byte_size());
        }
    }
}
