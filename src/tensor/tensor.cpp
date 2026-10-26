#include "minillm/tensor.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace minillm {
namespace {

/// Row-major packed strides for `shape`, in elements. Only called on shapes
/// check_shape() accepted, or views of them, so no product here overflows.
std::array<std::int64_t, kMaxDims> packed_strides(const Shape& shape) {
  std::array<std::int64_t, kMaxDims> strides{};
  std::int64_t acc = 1;
  for (int i = shape.ndim() - 1; i >= 0; --i) {
    strides[static_cast<std::size_t>(i)] = acc;
    acc *= shape[i];
  }
  // Dimensions past ndim() are never indexed with a non-zero value, but a
  // zero stride keeps Tensor::offset() harmless if they are.
  for (int i = shape.ndim(); i < kMaxDims; ++i) {
    strides[static_cast<std::size_t>(i)] = 0;
  }
  return strides;
}

/// Bytes from the first element of a tensor to the one `elements` further
/// on. For Q8_0 that is a whole number of blocks: every view keeps rows on
/// block boundaries, so only multiples of kQ8_0Block are ever passed.
std::size_t byte_offset(std::int64_t elements, DType dtype) {
  return dtype == DType::Q8_0
             ? static_cast<std::size_t>(elements / kQ8_0Block) * sizeof(BlockQ8_0)
             : static_cast<std::size_t>(elements) * dtype_size(dtype);
}

/// Rejects any shape a `dtype` tensor cannot have, and returns its byte count.
///
/// Besides the rank and the sign of each extent, every product a tensor of
/// this shape will ever form has to fit in int64: its packed strides, its
/// element count and its size in bytes. Multiplying the extents from the
/// innermost out forms exactly the strides packed_strides() does, then the
/// element count. A zero extent zeroes everything outside it, which is why
/// {2^62, 0, 2^62} is a valid empty tensor while {0, 2^62, 2^62}, whose
/// dimension 0 would need a stride of 2^124, is not.
///
/// A Q8_0 shape also needs a last dimension that is a whole number of blocks,
/// so that every row starts on one.
std::size_t check_shape(const Shape& shape, DType dtype) {
  if (shape.ndim() < 1 || shape.ndim() > kMaxDims) {
    throw std::invalid_argument("Tensor: rank must be 1.." + std::to_string(kMaxDims) + ", got " +
                                std::to_string(shape.ndim()));
  }
  for (int i = 0; i < shape.ndim(); ++i) {
    if (shape[i] < 0) {
      throw std::invalid_argument("Tensor: negative extent in shape " + shape.to_string());
    }
  }
  std::int64_t count = 1;
  for (int i = shape.ndim() - 1; i >= 0; --i) {
    if (__builtin_mul_overflow(count, shape[i], &count)) {
      throw std::invalid_argument("Tensor: shape " + shape.to_string() +
                                  " is too large: its strides or element count overflow int64");
    }
  }
  if (dtype == DType::Q8_0) {
    if (shape[shape.ndim() - 1] % kQ8_0Block != 0) {
      throw std::invalid_argument("Tensor: q8_0" + shape.to_string() +
                                  " needs a last dimension that is a multiple of " +
                                  std::to_string(kQ8_0Block) + ", the block size");
    }
  }
  std::int64_t bytes = 0;
  const bool overflow =
      dtype == DType::Q8_0
          ? __builtin_mul_overflow(count / kQ8_0Block,
                                   static_cast<std::int64_t>(sizeof(BlockQ8_0)), &bytes)
          : __builtin_mul_overflow(count, static_cast<std::int64_t>(dtype_size(dtype)), &bytes);
  if (overflow) {
    const std::string per = dtype == DType::Q8_0
                                ? " elements in 34-byte blocks of 32"
                                : " elements of " + std::to_string(dtype_size(dtype)) + " bytes";
    throw std::invalid_argument("Tensor: " + std::string(dtype_name(dtype)) + shape.to_string() +
                                " is too large: " + std::to_string(count) + per +
                                " overflow int64");
  }
  return static_cast<std::size_t>(bytes);
}

}  // namespace

std::size_t dtype_size(DType dt) {
  switch (dt) {
    case DType::F32:
      return 4;
    case DType::BF16:
    case DType::F16:
      return 2;
    case DType::Q8_0:
      break;
  }
  throw std::invalid_argument(
      "dtype_size: q8_0 has no per-element size (32 elements share a 34-byte block); use "
      "dtype_nbytes");
}

std::size_t dtype_nbytes(DType dt, std::int64_t numel) {
  if (numel < 0) {
    throw std::invalid_argument("dtype_nbytes: negative element count " + std::to_string(numel));
  }
  if (dt == DType::Q8_0) {
    if (numel % kQ8_0Block != 0) {
      throw std::invalid_argument("dtype_nbytes: " + std::to_string(numel) +
                                  " q8_0 elements are not a whole number of " +
                                  std::to_string(kQ8_0Block) + "-element blocks");
    }
    std::int64_t bytes = 0;
    if (__builtin_mul_overflow(numel / kQ8_0Block, static_cast<std::int64_t>(sizeof(BlockQ8_0)),
                               &bytes)) {
      throw std::invalid_argument("dtype_nbytes: " + std::to_string(numel) +
                                  " q8_0 elements overflow int64 bytes");
    }
    return static_cast<std::size_t>(bytes);
  }
  std::int64_t bytes = 0;
  if (__builtin_mul_overflow(numel, static_cast<std::int64_t>(dtype_size(dt)), &bytes)) {
    throw std::invalid_argument("dtype_nbytes: " + std::to_string(numel) + " " +
                                dtype_name(dt) + " elements overflow int64 bytes");
  }
  return static_cast<std::size_t>(bytes);
}

const char* dtype_name(DType dt) {
  switch (dt) {
    case DType::F32:
      return "f32";
    case DType::BF16:
      return "bf16";
    case DType::F16:
      return "f16";
    case DType::Q8_0:
      return "q8_0";
  }
  return "<invalid dtype>";
}

DType dtype_from_string(std::string_view s) {
  if (s == "F32" || s == "f32" || s == "float32") return DType::F32;
  if (s == "BF16" || s == "bf16" || s == "bfloat16") return DType::BF16;
  if (s == "F16" || s == "f16" || s == "float16") return DType::F16;
  throw std::invalid_argument("dtype_from_string: unsupported dtype '" + std::string(s) + "'");
}

// --------------------------------------------------------------------------
// Shape
// --------------------------------------------------------------------------

Shape::Shape(std::initializer_list<std::int64_t> dims) {
  if (dims.size() > static_cast<std::size_t>(kMaxDims)) {
    throw std::invalid_argument("Shape: at most " + std::to_string(kMaxDims) +
                                " dimensions, got " + std::to_string(dims.size()));
  }
  ndim_ = static_cast<int>(dims.size());
  std::copy(dims.begin(), dims.end(), dims_.begin());
}

Shape::Shape(const std::int64_t* dims, int ndim) {
  if (ndim < 0 || ndim > kMaxDims) {
    throw std::invalid_argument("Shape: at most " + std::to_string(kMaxDims) +
                                " dimensions, got " + std::to_string(ndim));
  }
  if (ndim > 0 && dims == nullptr) {
    throw std::invalid_argument("Shape: null dims pointer with ndim > 0");
  }
  ndim_ = ndim;
  for (int i = 0; i < ndim; ++i) dims_[static_cast<std::size_t>(i)] = dims[i];
}

std::int64_t Shape::operator[](int i) const {
  if (i < 0 || i >= ndim_) {
    throw std::out_of_range("Shape: dimension " + std::to_string(i) + " out of range for rank " +
                            std::to_string(ndim_));
  }
  return dims_[static_cast<std::size_t>(i)];
}

std::int64_t& Shape::operator[](int i) {
  if (i < 0 || i >= ndim_) {
    throw std::out_of_range("Shape: dimension " + std::to_string(i) + " out of range for rank " +
                            std::to_string(ndim_));
  }
  return dims_[static_cast<std::size_t>(i)];
}

std::int64_t Shape::numel() const {
  if (ndim_ == 0) return 0;
  // A zero extent makes the count 0 however large the others are, and
  // checking for one first makes the answer independent of the order in
  // which the rest would be multiplied.
  for (int i = 0; i < ndim_; ++i) {
    if (dims_[static_cast<std::size_t>(i)] == 0) return 0;
  }
  std::int64_t n = 1;
  for (int i = 0; i < ndim_; ++i) {
    if (__builtin_mul_overflow(n, dims_[static_cast<std::size_t>(i)], &n)) {
      throw std::overflow_error("Shape::numel: the element count of " + to_string() +
                                " overflows int64");
    }
  }
  return n;
}

bool Shape::operator==(const Shape& other) const {
  if (ndim_ != other.ndim_) return false;
  for (int i = 0; i < ndim_; ++i) {
    if (dims_[static_cast<std::size_t>(i)] != other.dims_[static_cast<std::size_t>(i)]) {
      return false;
    }
  }
  return true;
}

std::string Shape::to_string() const {
  std::ostringstream os;
  os << '[';
  for (int i = 0; i < ndim_; ++i) {
    if (i > 0) os << ", ";
    os << dims_[static_cast<std::size_t>(i)];
  }
  os << ']';
  return os.str();
}

// --------------------------------------------------------------------------
// Tensor
// --------------------------------------------------------------------------

Tensor Tensor::empty(const Shape& shape, DType dtype) {
  const std::size_t bytes = check_shape(shape, dtype);
  Tensor t;
  // make_shared<std::byte[]> gives us a correctly-aligned allocation for any
  // scalar type and a single control block; views share ownership through it.
  t.storage_ = std::make_shared<std::byte[]>(bytes);
  t.data_ = t.storage_.get();
  t.shape_ = shape;
  t.strides_ = packed_strides(shape);
  t.dtype_ = dtype;
  return t;
}

Tensor Tensor::zeros(const Shape& shape, DType dtype) {
  Tensor t = empty(shape, dtype);
  // empty() has checked that this product fits.
  std::memset(t.data_, 0, t.nbytes());
  return t;
}

Tensor Tensor::wrap(void* data, const Shape& shape, DType dtype) {
  check_shape(shape, dtype);
  if (data == nullptr && shape.numel() != 0) {
    throw std::invalid_argument("Tensor::wrap: null data for non-empty shape " + shape.to_string());
  }
  // BlockQ8_0 holds a uint16_t, so kernels read blocks through 2-byte loads.
  if (dtype == DType::Q8_0 && reinterpret_cast<std::uintptr_t>(data) % alignof(BlockQ8_0) != 0) {
    throw std::invalid_argument("Tensor::wrap: q8_0 data must be " +
                                std::to_string(alignof(BlockQ8_0)) + "-byte aligned");
  }
  Tensor t;
  t.data_ = data;
  t.shape_ = shape;
  t.strides_ = packed_strides(shape);
  t.dtype_ = dtype;
  return t;
}

std::int64_t Tensor::stride(int i) const {
  if (i < 0 || i >= shape_.ndim()) {
    throw std::out_of_range("Tensor::stride: dimension " + std::to_string(i) +
                            " out of range for " + to_string());
  }
  return strides_[static_cast<std::size_t>(i)];
}

std::size_t Tensor::nbytes() const { return dtype_nbytes(dtype_, numel()); }

bool Tensor::is_contiguous() const {
  const std::array<std::int64_t, kMaxDims> packed = packed_strides(shape_);
  for (int i = 0; i < shape_.ndim(); ++i) {
    // A dimension of extent 1 can carry any stride without changing the
    // addresses that are actually reachable.
    if (shape_[i] == 1) continue;
    if (strides_[static_cast<std::size_t>(i)] != packed[static_cast<std::size_t>(i)]) return false;
  }
  return true;
}

float* Tensor::f32() {
  if (dtype_ != DType::F32) {
    throw std::invalid_argument("Tensor::f32: tensor is " + std::string(dtype_name(dtype_)) +
                                ", not f32");
  }
  return static_cast<float*>(data_);
}

const float* Tensor::f32() const {
  if (dtype_ != DType::F32) {
    throw std::invalid_argument("Tensor::f32: tensor is " + std::string(dtype_name(dtype_)) +
                                ", not f32");
  }
  return static_cast<const float*>(data_);
}

Tensor Tensor::reshape(const Shape& shape) const {
  check_shape(shape, dtype_);
  if (!is_contiguous()) {
    throw std::invalid_argument("Tensor::reshape: tensor is not contiguous: " + to_string());
  }
  if (shape.numel() != shape_.numel()) {
    throw std::invalid_argument("Tensor::reshape: " + shape_.to_string() + " -> " +
                                shape.to_string() + " changes the element count");
  }
  Tensor t = *this;
  t.shape_ = shape;
  t.strides_ = packed_strides(shape);
  return t;
}

Tensor Tensor::slice(int dim, std::int64_t start, std::int64_t count) const {
  if (dim < 0 || dim >= shape_.ndim()) {
    throw std::out_of_range("Tensor::slice: dimension " + std::to_string(dim) +
                            " out of range for " + to_string());
  }
  // Compared without forming start + count, which can overflow.
  if (start < 0 || count < 0 || start > shape_[dim] || count > shape_[dim] - start) {
    throw std::out_of_range("Tensor::slice: " + std::to_string(count) + " entries from " +
                            std::to_string(start) + " out of range for dimension " +
                            std::to_string(dim) + " of " + to_string());
  }
  if (dtype_ == DType::Q8_0 && dim == shape_.ndim() - 1) {
    throw std::invalid_argument("Tensor::slice: cannot slice the last dimension of " + to_string() +
                                ": q8_0 elements are stored in blocks along it");
  }
  Tensor t = *this;
  t.shape_[dim] = count;
  // An empty tensor addresses nothing, and its strides can step far past the
  // end of its buffer, which may be zero bytes long, so its views keep its
  // pointer.
  if (numel() != 0) {
    t.data_ = static_cast<std::byte*>(data_) +
              byte_offset(start * strides_[static_cast<std::size_t>(dim)], dtype_);
  }
  return t;
}

Tensor Tensor::row(std::int64_t index) const {
  if (shape_.ndim() < 2) {
    throw std::invalid_argument("Tensor::row: needs rank >= 2, got " + to_string());
  }
  if (index < 0 || index >= shape_[0]) {
    throw std::out_of_range("Tensor::row: index " + std::to_string(index) +
                            " out of range for " + to_string());
  }
  std::int64_t dims[kMaxDims];
  for (int i = 1; i < shape_.ndim(); ++i) dims[i - 1] = shape_[i];

  Tensor t;
  t.storage_ = storage_;
  t.data_ = static_cast<std::byte*>(data_) + byte_offset(index * strides_[0], dtype_);
  t.shape_ = Shape(dims, shape_.ndim() - 1);
  for (int i = 1; i < shape_.ndim(); ++i) {
    t.strides_[static_cast<std::size_t>(i - 1)] = strides_[static_cast<std::size_t>(i)];
  }
  for (int i = shape_.ndim() - 1; i < kMaxDims; ++i) {
    t.strides_[static_cast<std::size_t>(i)] = 0;
  }
  t.dtype_ = dtype_;
  return t;
}

Tensor Tensor::copy_contiguous() const {
  if (is_empty()) return Tensor();
  Tensor out = empty(shape_, dtype_);
  const auto* src = static_cast<const std::byte*>(data_);
  auto* dst = static_cast<std::byte*>(out.data_);

  if (dtype_ == DType::Q8_0) {
    // A block is the smallest unit there is, so copy whole rows of blocks.
    // No view slices the last dimension, so its stride is always 1 and each
    // row is one run of bytes.
    const int last = shape_.ndim() - 1;
    const std::int64_t rows = numel() == 0 ? 0 : numel() / shape_[last];
    const std::size_t row_bytes = byte_offset(shape_[last], dtype_);
    std::int64_t index[kMaxDims] = {};
    for (std::int64_t r = 0; r < rows; ++r) {
      const std::int64_t off = offset(index[0], index[1], index[2], index[3]);
      std::memcpy(dst + static_cast<std::size_t>(r) * row_bytes, src + byte_offset(off, dtype_),
                  row_bytes);
      // Advance the index over every dimension but the last, odometer style.
      for (int d = last - 1; d >= 0; --d) {
        if (++index[d] < shape_[d]) break;
        index[d] = 0;
      }
    }
    return out;
  }

  const std::size_t esz = dtype_size(dtype_);

  // Walk the logical index space; rank is at most 4, so four nested loops
  // cover every case. Missing dimensions have extent 1.
  const std::int64_t d0 = shape_.ndim() > 0 ? shape_[0] : 1;
  const std::int64_t d1 = shape_.ndim() > 1 ? shape_[1] : 1;
  const std::int64_t d2 = shape_.ndim() > 2 ? shape_[2] : 1;
  const std::int64_t d3 = shape_.ndim() > 3 ? shape_[3] : 1;

  std::size_t out_index = 0;
  for (std::int64_t i0 = 0; i0 < d0; ++i0) {
    for (std::int64_t i1 = 0; i1 < d1; ++i1) {
      for (std::int64_t i2 = 0; i2 < d2; ++i2) {
        for (std::int64_t i3 = 0; i3 < d3; ++i3) {
          const std::size_t src_off = static_cast<std::size_t>(offset(i0, i1, i2, i3)) * esz;
          std::memcpy(dst + out_index * esz, src + src_off, esz);
          ++out_index;
        }
      }
    }
  }
  return out;
}

std::string Tensor::to_string() const {
  std::ostringstream os;
  os << dtype_name(dtype_) << shape_.to_string();
  if (!is_contiguous()) {
    os << " (strided";
    for (int i = 0; i < shape_.ndim(); ++i) {
      os << (i == 0 ? " " : ", ") << strides_[static_cast<std::size_t>(i)];
    }
    os << ')';
  }
  if (!owns_data()) os << " (view)";
  return os.str();
}

}  // namespace minillm
