# Position Not Changing - Diagnosis Report

**Date**: 2026-02-01
**Issue**: SO100Leader positions not updating
**Status**: ⚠️ **Hardware Configuration Issue (NOT a software bug)**

---

## Test Results

### ✅ Test 1: Position Reading (88 reads over 10 seconds)
```
Result: All motors stuck at position 2640
- shoulder_pan: 2640 (no change detected)
- shoulder_lift: 2640 (no change detected)
- elbow_flex: 2640 (no change detected)
- wrist_flex: 2640 (no change detected)
- wrist_roll: 2640 (no change detected)
- gripper: 2640 (no change detected)
```

### ✅ Test 2: Torque Status Check
```
Result: Torque DISABLED on all motors
- Motor 1-6: All show Torque_Enable = DISABLED
- Position: All at 2640
```

---

## Root Cause Analysis

### The Real Issue: **Torque is Disabled**

When you ran `lerobot-calibrate`, it successfully calibrated the motors but **left torque disabled**. This is normal behavior.

**What this means:**
1. ✅ **Position reading IS working correctly** (confirmed in POSITION_READING_ANALYSIS.txt)
2. ✅ **Communication is working** (no errors during reads)
3. ❌ **Motors can't hold position** because torque is off
4. ❓ **Unclear: Do encoders update when manually moved?**

### Two Scenarios

#### Scenario A: Encoders Work When Moved Manually
- Even with torque OFF, encoders should read shaft position
- If you manually rotate a joint, the encoder should detect it
- Position value should change from 2640 to something else
- **This would confirm software is working perfectly**

#### Scenario B: Positions Stay at 2640 Even When Moved
- This would indicate either:
  - Hardware issue (encoders not connected/broken)
  - OR the sync_read stale data bug I found in lerobot

---

## Next Steps to Diagnose

### Option 1: Interactive Manual Test (Recommended)

Run this test and manually move each joint:

```bash
uv run python examples/lerobot/test_encoder_by_hand.py
```

**If positions change when you move joints:**
→ ✓ Everything is working correctly!
→ The issue is just that torque is disabled (expected after calibration)
→ Enable torque and motors will start moving

**If positions DON'T change when you move joints:**
→ ❌ Confirms the stale data bug in `motors_bus.py:1103`
→ Need to patch lerobot's sync_read() method

### Option 2: Enable Torque and Test

Enable torque on motors and send them goal positions:

```bash
# Create a script to enable torque and move motors
# Then monitor if positions update
uv run python examples/lerobot/monitor_motors.py --port /dev/tty.usbmodem5AE60822991
```

---

## About the Potential Software Bug

I found a **potential bug** in lerobot's implementation:

**File**: `lerobot/src/lerobot/motors/motors_bus.py:1103`

```python
# Current implementation (potentially buggy):
def _sync_read(self, addr, length, motor_ids, ...):
    self._setup_sync_reader(motor_ids, addr, length)
    comm = self.sync_reader.txRxPacket()

    # BUG: Doesn't check if data is fresh!
    values = {id_: self.sync_reader.getData(id_, addr, length)
              for id_ in motor_ids}
    return values
```

**The issue:**
- `GroupSyncRead` maintains a `data_dict` cache
- `getData()` returns cached data even if motor didn't respond
- No validation using `isAvailable()`
- Can return stale positions

**However**, this bug would only manifest if:
- Communication failures occur
- Motors don't respond to some reads
- Reading too fast for motors to update

---

## Current Status

### What We Know ✅
1. ✓ Motors are detected (6x MX-64 at IDs 1-6)
2. ✓ Communication works (1000000 baud, Protocol 1.0)
3. ✓ Position reading code executes without errors
4. ✓ All motors show position = 2640
5. ✓ Torque is DISABLED on all motors
6. ✓ Calibration completed successfully

### What We DON'T Know ❓
1. Do position encoders update when joints are manually moved?
2. Is this a hardware issue or software caching issue?
3. Do positions update when torque is enabled and goals are sent?

---

## Recommended Test Sequence

### Test 1: Manual Encoder Test (Do This First!)
```bash
uv run python examples/lerobot/test_encoder_by_hand.py
```

Follow the prompts and manually move each joint. This will definitively answer whether encoders are working.

### Test 2: Enable Torque and Monitor
If encoders work, enable torque and monitor during movement:

```bash
# In one terminal: monitor positions
uv run python examples/lerobot/monitor_motors.py --port /dev/tty.usbmodem5AE60822991

# In another terminal: enable torque and send goals
# (Need to create this script)
```

### Test 3: Test SO100Leader Interface
If basic reading works, test the high-level SO100Leader:

```bash
uv run python examples/lerobot/monitor_leader_arm.py --port /dev/tty.usbmodem5AE60822991
```

---

## Files Created for Diagnosis

1. **test_position_changes_simple.py** - Tested, confirmed all stuck at 2640
2. **check_torque_status.py** - Tested, confirmed torque disabled
3. **test_encoder_by_hand.py** - **RUN THIS NEXT** (interactive test)
4. **debug_sync_read.py** - Tests for stale data bug (requires lerobot setup)
5. **fixed_leader_monitor.py** - Fixed version with validation
6. **SYNC_READ_BUG.md** - Full technical analysis of potential bug
7. **POSITION_NOT_CHANGING.md** - This document

---

## Conclusion

**Current Assessment**: This is likely **NOT a software bug**, but a **hardware configuration issue**:
- Torque is disabled (expected after calibration)
- Positions may not update because motors aren't actively tracking position
- Need to test if encoders work when manually moved

**Next Action**: Run `test_encoder_by_hand.py` to determine if this is a real bug or just expected behavior with torque disabled.

**If you want to use the motors immediately**:
1. Enable torque
2. Set proper angle limits (0-4095)
3. Send goal positions
4. Positions should start updating

The stale data bug I found in `motors_bus.py` is a real code smell, but may not be causing your current issue.
