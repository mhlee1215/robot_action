# SO100Leader Position Reading Bug Analysis

**Date**: 2026-02-01
**Issue**: Positions not changing when reading from SO100Leader
**Root Cause**: Stale data from GroupSyncRead cache

---

## The Problem

When using `SO100Leader.get_action()` to read motor positions, the values appear frozen or don't update correctly even when motors are physically moved.

## Root Cause Analysis

### Location of Bug

**File**: `/Users/minhaenglee/workspace/my_mujoco/lerobot/src/lerobot/motors/motors_bus.py`
**Method**: `_sync_read()` at line 1103

```python
def _sync_read(self, addr: int, length: int, motor_ids: list[int], ...) -> tuple[dict[int, int], int]:
    self._setup_sync_reader(motor_ids, addr, length)
    comm = self.sync_reader.txRxPacket()  # Send request, receive responses

    # BUG: No validation before getData()!
    values = {id_: self.sync_reader.getData(id_, addr, length) for id_ in motor_ids}
    return values, comm
```

### What's Happening

1. **GroupSyncRead maintains internal cache**: The `sync_reader` object has a `data_dict` that stores responses from motors
2. **clearParam() doesn't clear data**: At line 1107, `clearParam()` only clears the parameter list (which motors to query), NOT the cached data
3. **getData() returns stale data**: When a motor fails to respond to `txRxPacket()`, `getData()` still returns the OLD cached value from a previous read
4. **No validation**: The code doesn't check if data is actually fresh before using it

### The SDK Provides a Solution

The `GroupSyncRead` class has an `isAvailable(id, address, length)` method that checks if fresh data was received for a specific motor ID. The current implementation **doesn't use it**.

---

## Proof of Bug

### Scenario 1: Motor temporarily disconnected
```
Read #1: Motor 1 responds with position=2640 → cached in data_dict
Read #2: Motor 1 fails to respond → getData() still returns 2640 (stale!)
Read #3: Motor 1 fails to respond → getData() still returns 2640 (stale!)
```

Position appears frozen at 2640 even though the motor isn't responding.

### Scenario 2: Partial communication failure
```
Read #1: Motors 1-6 all respond correctly
Read #2: Only motors 1,2,3 respond; motors 4,5,6 timeout
         → Motors 4,5,6 return OLD positions from Read #1 (stale!)
```

Half the motors show frozen positions, but no error is reported.

### Scenario 3: High-frequency reading
```
Reading at 30Hz (33ms intervals)
Motors may not have time to update Present_Position register
getData() returns same value repeatedly (looks frozen but isn't stale)
```

This is a different issue but looks identical to the user.

---

## The Fix

### Option 1: Check isAvailable() before getData()

**In motors_bus.py line 1103**, replace:

```python
# OLD (buggy):
values = {id_: self.sync_reader.getData(id_, addr, length) for id_ in motor_ids}
```

With:

```python
# NEW (correct):
values = {}
for id_ in motor_ids:
    if self.sync_reader.isAvailable(id_, addr, length):
        values[id_] = self.sync_reader.getData(id_, addr, length)
    else:
        # Motor didn't respond - handle appropriately
        # Option A: Raise error
        raise ConnectionError(f"Motor {id_} did not respond")

        # Option B: Skip motor (return partial data)
        # continue

        # Option C: Use cached value with warning
        # logger.warning(f"Motor {id_} using stale data")
        # values[id_] = self.sync_reader.getData(id_, addr, length)
```

### Option 2: Clear data_dict explicitly

If the SDK doesn't provide a method to clear `data_dict`, add:

```python
def _setup_sync_reader(self, motor_ids: list[int], addr: int, length: int) -> None:
    self.sync_reader.clearParam()

    # ADDED: Clear cached data to prevent stale reads
    if hasattr(self.sync_reader, 'data_dict'):
        self.sync_reader.data_dict.clear()

    self.sync_reader.start_address = addr
    self.sync_reader.data_length = length
    for id_ in motor_ids:
        self.sync_reader.addParam(id_)
```

### Option 3: Add validation layer

Create a wrapper that validates freshness:

```python
def _sync_read_validated(self, addr: int, length: int, motor_ids: list[int], ...) -> dict[int, int]:
    self._setup_sync_reader(motor_ids, addr, length)
    comm = self.sync_reader.txRxPacket()

    if not self._is_comm_success(comm):
        raise ConnectionError(f"Communication failed: {self.packet_handler.getTxRxResult(comm)}")

    # Validate each motor responded
    values = {}
    failed_motors = []

    for id_ in motor_ids:
        if self.sync_reader.isAvailable(id_, addr, length):
            values[id_] = self.sync_reader.getData(id_, addr, length)
        else:
            failed_motors.append(id_)

    if failed_motors:
        raise ConnectionError(f"Motors {failed_motors} did not respond")

    return values, comm
```

---

## Testing the Fix

### Test 1: Use debug_sync_read.py

```bash
python examples/lerobot/debug_sync_read.py --port /dev/tty.usbmodem58760431551
```

This will show which motors have available data vs stale data:
```
Read #1:
  Motor 1: ✓ Available, value=2640
  Motor 2: ✓ Available, value=2650
  ...
  Motor 6: ❌ NOT Available (stale!), value=2640
```

### Test 2: Use fixed_leader_monitor.py

```bash
python examples/lerobot/fixed_leader_monitor.py --port /dev/tty.usbmodem58760431551 --rate 10
```

This uses the fixed read logic and shows validation status:
```
Motor                Position        Status          Notes
------------------------------------------------------------------------------
shoulder_pan         0.1234          ✓ FRESH
shoulder_lift        -0.5678         ⚠️  STALE        (cached data!)
elbow_flex          0.2345          ✓ FRESH
...
```

### Test 3: Move arm and check for changes

```bash
python examples/lerobot/debug_sync_read.py --port /dev/tty.usbmodem58760431551 --test-changes
```

Move each joint manually and verify changes are detected:
```
RESULTS:
Position changes detected:
   shoulder_pan         ✓ YES
   shoulder_lift        ✓ YES
   elbow_flex          ❌ NO (STUCK!)  ← This motor has stale data!
   ...
```

---

## Impact

**Severity**: High
**Affected Components**:
- SO100Leader, SO101Leader (any SOLeader)
- FeetechMotorsBus
- DynamixelMotorsBus (same bug likely exists)
- Any code using `sync_read()` from motors_bus.py

**Consequences**:
- Teleoperation may use stale position data
- Policies may receive incorrect observations
- Dataset collection may record frozen positions
- Robot safety compromised if stale data goes undetected

---

## Workarounds (Until Fixed)

### Workaround 1: Add delays between reads
```python
action = leader.get_action()
time.sleep(0.05)  # 50ms delay before next read
```

This reduces (but doesn't eliminate) the chance of stale data.

### Workaround 2: Read twice and compare
```python
action1 = leader.get_action()
time.sleep(0.01)
action2 = leader.get_action()

# Use action2 only if it differs from action1
if action1 != action2:
    action = action2
else:
    # Stale data detected!
    raise RuntimeError("Position data not updating")
```

### Workaround 3: Use low-level read with validation
```python
# Instead of:
action = leader.get_action()

# Use:
from examples.lerobot.fixed_leader_monitor import FixedLeaderMonitor
monitor = FixedLeaderMonitor(port, "workaround")
monitor.connect()
action, validation = monitor.read_with_validation()

# Check validation
if any(v != 'FRESH' for v in validation.values()):
    raise RuntimeError(f"Stale data: {validation}")
```

---

## Recommended Actions

1. **Immediate**: Test with `debug_sync_read.py` to confirm the issue
2. **Short-term**: Use `fixed_leader_monitor.py` for monitoring
3. **Long-term**: Submit patch to lerobot to fix `motors_bus.py`

---

## Files Created

1. `debug_sync_read.py` - Diagnostic tool to detect stale data
2. `fixed_leader_monitor.py` - Corrected monitor with validation
3. `SYNC_READ_BUG.md` - This document

---

## References

- LeRobot source: `/Users/minhaenglee/workspace/my_mujoco/lerobot/src/lerobot/`
- Bug location: `motors_bus.py:1103`
- GroupSyncRead protocol: `motors_bus.py:170-185`
- SDK documentation: scservo_sdk / dynamixel_sdk
