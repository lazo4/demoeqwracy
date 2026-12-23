use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, Cursor, Read, Seek},
    path::Path,
};

use byteorder::{LittleEndian, ReadBytesExt};
use memmap2::Mmap;

fn read_gguf_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = r.read_u64::<LittleEndian>()? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_gguf_bool<R: Read>(r: &mut R) -> io::Result<bool> {
    match r.read_u8()? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GGUF bool byte: {other:#04x} (expected 0 or 1)"),
        )),
    }
}

#[derive(Debug)]
pub struct GgufFile {
    pub metadata: HashMap<String, GgufMetadataValue>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub alignment: u64,
    pub mmap: Mmap,
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub ggml_type: GgmlTensorType,
}

#[derive(Debug)]
pub enum GgufMetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    fn read_from<R: Read>(r: &mut R, val_type: u32) -> io::Result<GgufMetadataValue> {
        match val_type {
            0 => Ok(Self::Uint8(r.read_u8()?)),
            1 => Ok(Self::Int8(r.read_i8()?)),
            2 => Ok(Self::Uint16(r.read_u16::<LittleEndian>()?)),
            3 => Ok(Self::Int16(r.read_i16::<LittleEndian>()?)),
            4 => Ok(Self::Uint32(r.read_u32::<LittleEndian>()?)),
            5 => Ok(Self::Int32(r.read_i32::<LittleEndian>()?)),
            6 => Ok(Self::Float32(r.read_f32::<LittleEndian>()?)),
            7 => Ok(Self::Bool(read_gguf_bool(r)?)),
            8 => Ok(Self::String(read_gguf_string(r)?)),
            9 => {
                let elem_type = r.read_u32::<LittleEndian>()?;
                let len = r.read_u64::<LittleEndian>()? as usize;

                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(Self::read_from(r, elem_type)?);
                }

                Ok(Self::Array(items))
            }
            10 => Ok(Self::Uint64(r.read_u64::<LittleEndian>()?)),
            11 => Ok(Self::Int64(r.read_i64::<LittleEndian>()?)),
            12 => Ok(Self::Float64(r.read_f64::<LittleEndian>()?)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid Uint8 value",
            )),
        }
    }
}

#[allow(non_camel_case_types)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlTensorType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
}

impl TryFrom<u32> for GgmlTensorType {
    type Error = io::Error;

    fn try_from(v: u32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown ggml_type: {v}"),
            )),
        }
    }
}

pub fn parse_gguf(file: &Path) -> io::Result<GgufFile> {
    let file = File::open(file)?;
    let mmap = unsafe { Mmap::map(&file)? };

    let mut reader = Cursor::new(&mmap);

    let mut magic = [0; 4];
    reader.read_exact(&mut magic)?;

    if &magic != b"GGUF" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Not a GGUF file",
        ));
    }

    let version = reader.read_u32::<LittleEndian>()?;
    let tensor_count = reader.read_u64::<LittleEndian>()?;
    let kv_count = reader.read_u64::<LittleEndian>()?;

    if version != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid GGUF version",
        ));
    }

    let mut gguf_metadata = HashMap::new();

    for _ in 0..kv_count {
        let key = read_gguf_string(&mut reader)?;
        let val_type = reader.read_u32::<LittleEndian>()?;
        let val = GgufMetadataValue::read_from(&mut reader, val_type)?;

        gguf_metadata.insert(key, val);
    }

    // Parse tensor info
    let mut tensor_info = Vec::new();
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut reader)?;
        let n_dimensions = reader.read_u32::<LittleEndian>()?;
        let mut shape = Vec::new();

        for _ in 0..n_dimensions {
            let dim = reader.read_u64::<LittleEndian>()?;
            shape.push(dim);
        }

        let ggml_type = GgmlTensorType::try_from(reader.read_u32::<LittleEndian>()?)?;
        let offset = reader.read_u64::<LittleEndian>()?;

        tensor_info.push(TensorInfo {
            name,
            shape,
            ggml_type,
            offset,
        });
    }

    let alignment = match gguf_metadata.get("general.alignment") {
        Some(GgufMetadataValue::Uint32(a)) => *a as u64,
        Some(GgufMetadataValue::Uint64(a)) => *a,
        Some(GgufMetadataValue::Int32(a)) if *a > 0 => *a as u64,
        Some(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid general.alignment type or value",
            ));
        }
        None => 32,
    };

    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid alignment: {alignment} (must be a power of 2)"),
        ));
    }

    // 2. Get current byte position right after the tensor_info table
    let current_pos = reader.stream_position()?;

    // 3. Align up to the next multiple of `alignment`
    let padding = (alignment - (current_pos % alignment)) % alignment;
    let data_offset = current_pos + padding;

    Ok(GgufFile {
        metadata: gguf_metadata,
        tensors: tensor_info,
        data_offset,
        alignment,
        mmap,
    })
}
