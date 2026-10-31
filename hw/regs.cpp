#include "hw/regs.h"

namespace tickrt {

namespace {

// Length first, so moving an element from one vector to the next changes the hash.
void hashVector(Fnv1a& h, const std::vector<uint64_t>& v) {
  h.add(static_cast<uint64_t>(v.size()));
  h.addBytes(v.data(), v.size() * sizeof(uint64_t));
}

}  // namespace

DeviceRegs::DeviceRegs(const DeviceConfig& c)
    : doorbell(c.num_hw_queues, 0),
      rptr(c.num_hw_queues, 0),
      fence(c.num_hw_queues, 0),
      semaphore(c.num_semaphores, 0),
      sem_timestamp(c.num_semaphores, 0) {}

void DeviceRegs::hashInto(Fnv1a& h) const {
  hashVector(h, doorbell);
  hashVector(h, rptr);
  hashVector(h, fence);
  hashVector(h, semaphore);
  hashVector(h, sem_timestamp);
  h.add(status);
  h.add(error);
  h.add(irq);
}

}  // namespace tickrt
