from predictor import predict_label
import pandas as pd
import sys

def load_training_data():
    """Load the training data from CSV file"""
    try:
        data = pd.read_csv("dataset/weather_feel_dataset_350_samples.csv")
        return dict(zip(data["temperature"], data["label"]))
    except FileNotFoundError:
        print("❌ Error: Dataset file not found!")
        print("Please ensure 'dataset/weather_feel_dataset_350_samples.csv' exists.")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        sys.exit(1)

def get_user_temperature():
    """Get temperature input from user with validation"""
    while True:
        try:
            user_input = input("Enter today's temperature in °C (or 'q' to quit): ").strip()
            
            if user_input.lower() in ['q', 'quit', 'exit']:
                print("👋 Goodbye! Stay weather-aware!")
                sys.exit(0)
            
            user_temp = float(user_input)
            
            # Reasonable temperature range check
            if user_temp < -50 or user_temp > 60:
                print("⚠️  Warning: Temperature seems extreme. Please enter a value between -50°C and 60°C.")
                continue
                
            return user_temp
            
        except ValueError:
            print("❌ Invalid input! Please enter a valid number.")
        except KeyboardInterrupt:
            print("\n👋 Goodbye! Stay weather-aware!")
            sys.exit(0)

def display_result(temperature, feel):
    """Display the prediction result with formatting"""
    print(f"\n{'='*50}")
    print(f"🌡️  WEATHER FEEL PREDICTION")
    print(f"{'='*50}")
    print(f"📍 Temperature: {temperature}°C")
    print(f"🎯 Feels Like: {feel.upper()}")
    
    # Add some contextual advice based on the feeling
    advice_map = {
        "very cold": "🧥 Bundle up! Stay warm and cozy.",
        "cold": "🧣 A jacket would be perfect today.",
        "pleasant": "😊 Great weather! Enjoy your day!",
        "comfortable": "👕 Perfect conditions for any activity.",
        "warm": "😎 Light clothing recommended.",
        "hot": "🌞 Stay hydrated and seek shade.",
        "very hot": "🔥 Extreme heat! Stay indoors if possible."
    }
    
    advice = advice_map.get(feel.lower(), "🌤️ Have a great day!")
    print(f"💡 Advice: {advice}")
    print(f"{'='*50}")

def main():
    """Main application loop"""
    print("🌤️  Welcome to Interactive Weather Feel Predictor!")
    print("🔬 Using Nearest Neighbor Algorithm for prediction")
    print("-" * 50)
    
    # Load training data
    temp_data = load_training_data()
    print(f"✅ Training data loaded with {len(temp_data)} temperature points")
    
    # Main interaction loop
    while True:
        try:
            user_temp = get_user_temperature()
            feel = predict_label(user_temp, temp_data)
            display_result(user_temp, feel)
            
            # Ask if user wants to continue
            while True:
                choice = input("\nWould you like to check another temperature? (y/n): ").strip().lower()
                if choice in ['y', 'yes']:
                    break
                elif choice in ['n', 'no', 'q', 'quit', 'exit']:
                    print("\n👋 Thank you for using Weather Feel Predictor! Stay vibey!")
                    return
                else:
                    print("Please enter 'y' for yes or 'n' for no.")
                    
        except Exception as e:
            print(f"❌ An unexpected error occurred: {e}")
            print("Please try again.")

if __name__ == "__main__":
    main()
