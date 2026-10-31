#pragma once

#include <cstdint>

namespace tickrt {

// A simulated address is 64 bits. The top 8 bits are the address space tag:
// 1 = host memory, 16 + d = memory of GPU d (d < 16), 0 = invalid. The low 56 bits are the offset.
constexpr uint64_t kOffsetMask = (1ull << 56) - 1;
constexpr int kMaxDevices = 16;

namespace address_detail {
constexpr uint64_t kHostTag = 1;
constexpr uint64_t kDeviceTagBase = 16;
constexpr uint64_t tagOf(uint64_t a) { return a >> 56; }
}  // namespace address_detail

// Precondition: off <= kOffsetMask.
constexpr uint64_t makeHostAddr(uint64_t off) {
  return (address_detail::kHostTag << 56) | (off & kOffsetMask);
}

// Precondition: 0 <= dev < kMaxDevices and off <= kOffsetMask.
constexpr uint64_t makeDeviceAddr(int dev, uint64_t off) {
  return ((address_detail::kDeviceTagBase + static_cast<uint64_t>(dev)) << 56) | (off & kOffsetMask);
}

constexpr bool isHostAddr(uint64_t a) { return address_detail::tagOf(a) == address_detail::kHostTag; }

constexpr bool isDeviceAddr(uint64_t a) {
  const uint64_t tag = address_detail::tagOf(a);
  return tag >= address_detail::kDeviceTagBase && tag < address_detail::kDeviceTagBase + kMaxDevices;
}

// The GPU index of a device address, or -1 when a is not a device address.
constexpr int addrDevice(uint64_t a) {
  return isDeviceAddr(a) ? static_cast<int>(address_detail::tagOf(a) - address_detail::kDeviceTagBase) : -1;
}

constexpr uint64_t addrOffset(uint64_t a) { return a & kOffsetMask; }

}  // namespace tickrt
