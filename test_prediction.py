#!/usr/bin/env python3
"""
Test script to verify the prediction functionality
"""

from predictor import predict_label
import pandas as pd

def test_prediction():
    """Test the prediction functionality with sample temperatures"""
    
    # Load training data
    try:
        data = pd.read_csv("dataset/weather_feel_dataset_350_samples.csv")
        temp_data = dict(zip(data["temperature"], data["label"]))
        print("✅ Training data loaded successfully!")
        print(f"📊 Training data: {len(temp_data)} unique temperature points")
        print(f"🎯 Total samples: {len(data)}")
        print()
        
    except Exception as e:
        print(f"❌ Error loading training data: {e}")
        return
    
    # Test temperatures
    test_temperatures = [8, 12, 18, 22, 27, 33, 38, 42]
    
    print("🧪 Testing predictions:")
    print("=" * 50)
    
    for temp in test_temperatures:
        try:
            feel = predict_label(temp, temp_data)
            print(f"🌡️  {temp:2.0f}°C → {feel.upper():12}")
        except Exception as e:
            print(f"❌ Error predicting {temp}°C: {e}")
    
    print("=" * 50)
    print("✅ All tests completed!")

if __name__ == "__main__":
    test_prediction()
