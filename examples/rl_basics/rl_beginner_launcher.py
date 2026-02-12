"""
RL Beginner Examples - Quick Start Launcher

This script helps you run the beginner RL examples interactively.
Based on the RL Beginner Guide, these are MNIST-level environments for learning RL.
"""

import sys


def print_menu():
    """Display the main menu."""
    print("\n" + "=" * 70)
    print("  RL Beginner Examples - Choose Your Environment")
    print("=" * 70)
    print("\n1. CartPole PPO - The 'MNIST of RL' (RECOMMENDED START)")
    print("   • 4D state space, 2 actions")
    print("   • Clear success condition")
    print("   • Extremely fast to train (~5 min)")
    print("   • Learn: Policy gradients, advantage estimation")
    print()
    print("2. CartPole DQN - Alternative Algorithm")
    print("   • Same environment as #1")
    print("   • Simpler algorithm for discrete actions")
    print("   • Learn: Q-learning, experience replay, target networks")
    print()
    print("3. MountainCar DQN - Sparse Rewards Challenge")
    print("   • 2D state space, 3 actions")
    print("   • Sparse reward (only at goal)")
    print("   • Learn: Exploration vs exploitation, why greedy fails")
    print()
    print("4. Exit")
    print("=" * 70)


def main():
    """Main launcher."""

    while True:
        print_menu()

        try:
            choice = input("\nEnter your choice (1-4): ").strip()

            if choice == "1":
                print("\n🚀 Launching CartPole PPO...")
                print("This will take about 5 minutes to train.\n")
                import examples.cartpole_ppo as cartpole_ppo
                # The script runs automatically when imported

            elif choice == "2":
                print("\n🚀 Launching CartPole DQN...")
                print("This will take about 5 minutes to train.\n")
                import examples.cartpole_dqn as cartpole_dqn

            elif choice == "3":
                print("\n🚀 Launching MountainCar DQN...")
                print("This will take about 10 minutes to train.\n")
                import examples.mountaincar_dqn as mountaincar_dqn

            elif choice == "4":
                print("\n👋 Happy learning!")
                sys.exit(0)

            else:
                print("\n❌ Invalid choice. Please enter 1-4.")
                continue

            # Ask if user wants to continue
            continue_choice = input("\n\nRun another example? (y/n): ").strip().lower()
            if continue_choice != 'y':
                print("\n👋 Happy learning!")
                break

        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Exiting...")
            sys.exit(0)
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Returning to menu...")


if __name__ == "__main__":
    print("\n" + "🎓 " * 20)
    print("  Welcome to RL Beginner Examples!")
    print("  Based on the RL Beginner Practical Guide")
    print("🎓 " * 20)

    print("\n📚 Quick Tips:")
    print("  • Start with CartPole PPO if you're new to RL")
    print("  • Each example is self-contained and educational")
    print("  • Check the code - it's designed to be readable!")
    print("  • Training curves will be saved as PNG files")

    main()
