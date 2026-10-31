#include "hw/packet.h"

#include <cstring>
#include <type_traits>

namespace tickrt {

static_assert(std::is_trivially_copyable_v<CommandPacket>);
static_assert(std::has_unique_object_representations_v<CommandPacket>, "CommandPacket must have no padding");

// The packet is stored as its object representation (little-endian on every supported host).
void writePacket(PagedMemory& host, uint64_t off, const CommandPacket& p) {
  std::array<uint8_t, kPacketBytes> bytes;
  std::memcpy(bytes.data(), &p, kPacketBytes);
  host.write(off, bytes);
}

CommandPacket readPacket(const PagedMemory& host, uint64_t off) {
  std::array<uint8_t, kPacketBytes> bytes;
  host.read(off, bytes);
  CommandPacket p;
  std::memcpy(&p, bytes.data(), kPacketBytes);
  return p;
}

}  // namespace tickrt
