#!/usr/bin/env python3
"""
Check connected robot motors using lerobot library.
Displays information about physical motors connected via USB/serial including EEPROM data.

Usage:
    python check_motor_info.py                                    # Scan all ports
    python check_motor_info.py --port /dev/tty.usbmodem5AE60822991    # Scan specific port
"""

import sys
import argparse

try:
    import lerobot
    print(f"✓ LeRobot version: {lerobot.__version__}\n")
except ImportError as e:
    print(f"❌ Error importing lerobot: {e}")
    print("\nPlease install lerobot:")
    print("  cd lerobot && uv pip install -e .")
    sys.exit(1)


def scan_port_for_motors(port):
    """Scan a specific port for motors using both Protocol 1.0 and 2.0."""
    print("=" * 80)
    print(f"SCANNING PORT: {port}")
    print("=" * 80)

    try:
        import dynamixel_sdk as dxl

        print(f"\nScanning {port} for Dynamixel motors...\n")

        all_results = {}

        # Test Protocol 2.0 first (newer motors)
        print("Testing Protocol 2.0 (newer Dynamixel models)...")
        port_handler = dxl.PortHandler(port)

        if not port_handler.openPort():
            print("❌ Cannot open port")
            return None

        baudrates = [1000000, 57600, 115200, 2000000, 4000000]
        packet_handler_v2 = dxl.PacketHandler(2.0)

        for baudrate in baudrates:
            if port_handler.setBaudRate(baudrate):
                data_list, comm = packet_handler_v2.broadcastPing(port_handler)
                if comm == dxl.COMM_SUCCESS and data_list:
                    print(f"  ✓ Found {len(data_list)} motor(s) at {baudrate} bps (Protocol 2.0)")
                    all_results[baudrate] = {'protocol': 2.0, 'motors': data_list}

        # Test Protocol 1.0 (older motors)
        print("\nTesting Protocol 1.0 (older Dynamixel models)...")
        packet_handler_v1 = dxl.PacketHandler(1.0)

        for baudrate in baudrates:
            if port_handler.setBaudRate(baudrate):
                # Protocol 1.0 doesn't support broadcast ping well, so ping individual IDs
                found_motors = {}
                for motor_id in range(1, 25):  # Check IDs 1-24
                    model_number, result, error = packet_handler_v1.ping(port_handler, motor_id)
                    if result == dxl.COMM_SUCCESS:
                        found_motors[motor_id] = [model_number]

                if found_motors:
                    print(f"  ✓ Found {len(found_motors)} motor(s) at {baudrate} bps (Protocol 1.0)")
                    all_results[baudrate] = {'protocol': 1.0, 'motors': found_motors}

        port_handler.closePort()

        if not all_results:
            print("\n❌ No motors found")
            print("\nTroubleshooting:")
            print("  • Check if motors are powered on")
            print("  • Verify USB connection")
            print("  • Try a different port")
            return None

        # Display results
        print("\n" + "=" * 80)
        print("SCAN RESULTS")
        print("=" * 80)

        for baudrate, info in all_results.items():
            protocol = info['protocol']
            motor_ids = info['motors']
            print(f"\nBaudrate {baudrate} (Protocol {protocol}):")
            for motor_id, model_info in motor_ids.items():
                model_number = model_info[0]
                model_name = get_model_name(model_number)
                print(f"  • ID {motor_id}: {model_name} (Model #{model_number})")

        return all_results

    except ImportError as e:
        print(f"❌ Cannot import dynamixel_sdk: {e}")
        print("\nMake sure dynamixel-sdk is installed:")
        print("  pip install dynamixel-sdk")
        return None
    except Exception as e:
        print(f"❌ Error scanning port: {e}")
        import traceback
        traceback.print_exc()
        return None


def read_motor_details(port, baudrate, motor_id, protocol=2.0):
    """Read detailed EEPROM and RAM data from a specific motor."""
    try:
        import dynamixel_sdk as dxl

        port_handler = dxl.PortHandler(port)
        packet_handler = dxl.PacketHandler(protocol)

        if not port_handler.openPort():
            print(f"  ✗ Cannot open port {port}")
            return None, None

        if not port_handler.setBaudRate(baudrate):
            print(f"  ✗ Cannot set baudrate {baudrate}")
            port_handler.closePort()
            return None, None

        # EEPROM and RAM maps differ between Protocol 1.0 and 2.0
        if protocol == 1.0:
            # Protocol 1.0 addresses (MX series and older)
            eeprom_map = {
                0: ("Model_Number", 2),
                2: ("Firmware_Version", 1),
                3: ("ID", 1),
                4: ("Baud_Rate", 1),
                5: ("Return_Delay_Time", 1),
                6: ("CW_Angle_Limit", 2),
                8: ("CCW_Angle_Limit", 2),
                11: ("Temperature_Limit", 1),
                12: ("Min_Voltage_Limit", 1),
                13: ("Max_Voltage_Limit", 1),
                14: ("Max_Torque", 2),
                16: ("Status_Return_Level", 1),
                17: ("Alarm_LED", 1),
                18: ("Shutdown", 1),
            }

            ram_map = {
                24: ("Torque_Enable", 1),
                25: ("LED", 1),
                26: ("D_Gain", 1),
                27: ("I_Gain", 1),
                28: ("P_Gain", 1),
                30: ("Goal_Position", 2),
                32: ("Moving_Speed", 2),
                34: ("Torque_Limit", 2),
                36: ("Present_Position", 2),
                38: ("Present_Speed", 2),
                40: ("Present_Load", 2),
                42: ("Present_Voltage", 1),
                43: ("Present_Temperature", 1),
                44: ("Registered", 1),
                46: ("Moving", 1),
                47: ("Lock", 1),
                48: ("Punch", 2),
            }
        else:
            # Protocol 2.0 addresses
            eeprom_map = {
                0: ("Model_Number", 2),
                2: ("Model_Information", 4),
                6: ("Firmware_Version", 1),
                7: ("ID", 1),
                8: ("Baud_Rate", 1),
                9: ("Return_Delay_Time", 1),
                10: ("Drive_Mode", 1),
                11: ("Operating_Mode", 1),
                12: ("Secondary_ID", 1),
                13: ("Protocol_Type", 1),
                20: ("Homing_Offset", 4),
                24: ("Moving_Threshold", 4),
                31: ("Temperature_Limit", 1),
                32: ("Max_Voltage_Limit", 2),
                34: ("Min_Voltage_Limit", 2),
                36: ("PWM_Limit", 2),
                38: ("Current_Limit", 2),
                40: ("Acceleration_Limit", 4),
                44: ("Velocity_Limit", 4),
                48: ("Max_Position_Limit", 4),
                52: ("Min_Position_Limit", 4),
                63: ("Shutdown", 1),
            }

            ram_map = {
                64: ("Torque_Enable", 1),
                65: ("LED", 1),
                70: ("Hardware_Error_Status", 1),
                76: ("Velocity_I_Gain", 2),
                78: ("Velocity_P_Gain", 2),
                80: ("Position_D_Gain", 2),
                82: ("Position_I_Gain", 2),
                84: ("Position_P_Gain", 2),
                100: ("Goal_PWM", 2),
                102: ("Goal_Current", 2),
                104: ("Goal_Velocity", 4),
                108: ("Profile_Acceleration", 4),
                112: ("Profile_Velocity", 4),
                116: ("Goal_Position", 4),
                122: ("Moving", 1),
                124: ("Present_PWM", 2),
                126: ("Present_Current", 2),
                128: ("Present_Velocity", 4),
                132: ("Present_Position", 4),
                144: ("Present_Input_Voltage", 2),
                146: ("Present_Temperature", 1),
            }

        # Read EEPROM
        eeprom_data = {}
        for address, (name, size) in eeprom_map.items():
            try:
                if size == 1:
                    value, result, error = packet_handler.read1ByteTxRx(port_handler, motor_id, address)
                elif size == 2:
                    value, result, error = packet_handler.read2ByteTxRx(port_handler, motor_id, address)
                elif size == 4:
                    value, result, error = packet_handler.read4ByteTxRx(port_handler, motor_id, address)
                else:
                    continue

                if result == dxl.COMM_SUCCESS:
                    eeprom_data[name] = value
            except Exception:
                pass

        # Read RAM
        ram_data = {}
        for address, (name, size) in ram_map.items():
            try:
                if size == 1:
                    value, result, error = packet_handler.read1ByteTxRx(port_handler, motor_id, address)
                elif size == 2:
                    value, result, error = packet_handler.read2ByteTxRx(port_handler, motor_id, address)
                elif size == 4:
                    value, result, error = packet_handler.read4ByteTxRx(port_handler, motor_id, address)
                else:
                    continue

                if result == dxl.COMM_SUCCESS:
                    ram_data[name] = value
            except Exception:
                pass

        port_handler.closePort()
        return eeprom_data, ram_data

    except ImportError:
        return None, None
    except Exception:
        return None, None


def display_motor_details(port, scan_results):
    """Display detailed information for all motors found."""
    print("\n" + "=" * 80)
    print("DETAILED MOTOR INFORMATION")
    print("=" * 80)

    for baudrate, info in scan_results.items():
        protocol = info['protocol']
        motor_ids = info['motors']

        print(f"\nBaudrate: {baudrate} (Protocol {protocol})")
        print("-" * 80)

        for motor_id, model_info in motor_ids.items():
            model_number = model_info[0]
            model_name = get_model_name(model_number)

            print(f"\n  Motor ID: {motor_id}")
            print(f"  Model: {model_name} (#{model_number})")
            print(f"  Protocol: {protocol}")
            print("  " + "-" * 76)

            eeprom_data, ram_data = read_motor_details(port, baudrate, motor_id, protocol)

            if eeprom_data:
                print("\n  EEPROM (Configuration):")
                for key, value in sorted(eeprom_data.items()):
                    if "Voltage" in key:
                        print(f"    {key:.<35} {value/10:.1f}V")
                    elif "Temperature" in key:
                        print(f"    {key:.<35} {value}°C")
                    elif key == "Baud_Rate":
                        if protocol == 1.0:
                            # Protocol 1.0 baudrate calculation
                            baud_value = 2000000 / (value + 1) if value >= 0 else "Unknown"
                        else:
                            baud_value = 2000000 / (value + 1) if value >= 0 else "Unknown"
                        print(f"    {key:.<35} {baud_value} bps")
                    elif "Position" in key or "Limit" in key or "Angle" in key:
                        print(f"    {key:.<35} {value} (0x{value:X})")
                    else:
                        print(f"    {key:.<35} {value}")

            if ram_data:
                print("\n  RAM (Current State):")
                for key, value in sorted(ram_data.items()):
                    if "Voltage" in key:
                        print(f"    {key:.<35} {value/10:.1f}V")
                    elif "Temperature" in key:
                        print(f"    {key:.<35} {value}°C")
                    elif "Position" in key:
                        print(f"    {key:.<35} {value} (0x{value:X})")
                    elif key == "Torque_Enable":
                        status = "ENABLED" if value == 1 else "DISABLED"
                        print(f"    {key:.<35} {status}")
                    elif key == "Moving":
                        status = "MOVING" if value == 1 else "STOPPED"
                        print(f"    {key:.<35} {status}")
                    elif "Load" in key:
                        # Protocol 1.0 load is 10-bit value with direction
                        direction = "CCW" if value & 0x400 else "CW"
                        load_value = value & 0x3FF
                        print(f"    {key:.<35} {load_value} {direction}")
                    else:
                        print(f"    {key:.<35} {value}")

            print()


def get_model_name(model_number):
    """Convert model number to model name."""
    model_map = {
        # Protocol 1.0 models (MX, AX, RX, EX series)
        12: "AX-12",
        18: "AX-18",
        24: "RX-24F",
        28: "RX-28",
        29: "MX-28",
        30: "MX-28-2",
        54: "MX-64",
        55: "MX-64-2",
        107: "EX-106+",
        310: "MX-12W",
        320: "MX-28",
        360: "MX-64",
        2561: "MX-106",  # 0x0A01
        2562: "MX-106-2",  # 0x0A02
        2563: "MX-64",  # 0x0A03 - Your motors!

        # Protocol 2.0 models (X, P series)
        1010: "XL330-M077",
        1020: "XL330-M288",
        1060: "XL430-W250",
        1080: "XC430-W150",
        1090: "XC430-W240",
        1100: "2XL430-W250",
        1110: "XC330-T288",
        1120: "XC330-T181",
        1130: "XC330-M288",
        1140: "XC330-M181",
        1150: "XL330-W288",
        1160: "XL330-W181",
        1200: "XM430-W210",
        1210: "XM430-W350",
        1220: "XH430-W210",
        1230: "XH430-W350",
        1270: "XM540-W150",
        1280: "XM540-W270",
        1300: "XH540-W150",
        1310: "XH540-W270",
        1330: "XH540-V150",
        1340: "XH540-V270",
    }
    return model_map.get(model_number, f"Unknown (#{model_number})")


def find_all_ports():
    """Find all available serial ports."""
    try:
        from lerobot.scripts.lerobot_find_port import find_available_ports

        ports = find_available_ports()

        # Filter to likely motor ports
        likely_ports = [p for p in ports if 'USB' in p or 'ttyUSB' in p or 'cu.usbserial' in p or 'ttyACM' in p or 'usbmodem' in p]

        return likely_ports
    except ImportError:
        return []


def main():
    parser = argparse.ArgumentParser(
        description='Check connected robot motors and display detailed information',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python check_motor_info.py
      Scan all available USB ports

  python check_motor_info.py --port /dev/tty.usbmodem5AE60822991
      Scan specific port with full EEPROM and RAM data
        """
    )

    parser.add_argument('--port', '-p', type=str,
                       help='Specific serial port to scan (e.g., /dev/ttyUSB0, /dev/tty.usbmodem5AE60822991)')
    parser.add_argument('--detailed', '-d', action='store_true',
                       help='Show detailed EEPROM and RAM data for each motor')

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("LEROBOT MOTOR INFORMATION CHECKER")
    print("=" * 80 + "\n")

    # If specific port provided
    if args.port:
        scan_results = scan_port_for_motors(args.port)
        if scan_results and args.detailed:
            display_motor_details(args.port, scan_results)
        return

    # Otherwise scan all likely ports
    print("Finding available ports...")
    ports = find_all_ports()

    if not ports:
        print("❌ No likely USB ports found")
        print("\nMake sure motors are:")
        print("  • Powered on")
        print("  • Connected via USB")
        return

    print(f"✓ Found {len(ports)} likely port(s):\n")
    for i, port in enumerate(ports, 1):
        print(f"  {i}. {port}")

    print("\n" + "=" * 80)

    # Scan each port
    for port in ports:
        scan_results = scan_port_for_motors(port)
        if scan_results and args.detailed:
            display_motor_details(port, scan_results)

    print("\n" + "=" * 80)
    print("Scan complete!")
    print("\nTo see detailed motor information, run:")
    print("  python check_motor_info.py --port <your_port> --detailed")
    print("=" * 80)


if __name__ == "__main__":
    main()
