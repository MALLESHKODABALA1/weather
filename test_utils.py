#!/usr/bin/env python3
"""
Test script to verify utility functions
"""

from utils.helper import analyze_training_data, batch_predict, calculate_accuracy
import pandas as pd

def test_utils():
    """Test the utility functions"""
    
    print("🧪 Testing Utility Functions")
    print("=" * 50)
    
    # Test 1: Analyze training data
    print("1. Testing analyze_training_data():")
    analysis = analyze_training_data()
    if analysis:
        print(f"   ✅ Total entries: {analysis['total_entries']}")
        print(f"   ✅ Temperature range: {analysis['temperature_range']}")
        print(f"   ✅ Unique labels: {analysis['unique_labels']}")
        print(f"   ✅ Label distribution: {analysis['label_distribution']}")
        print(f"   ✅ Average interval: {analysis['avg_interval']:.1f}°C")
    else:
        print("   ❌ Failed to analyze training data")
    
    print()
    
    # Test 2: Batch predictions
    print("2. Testing batch_predict():")
    # Load training data
    data = pd.read_csv("dataset/weather_feel_dataset_350_samples.csv")
    temp_data = dict(zip(data["temperature"], data["label"]))
    
    test_temps = [17, 23, 31, 36]
    results = batch_predict(test_temps, temp_data)
    
    for result in results:
        print(f"   ✅ {result['temperature']}°C → {result['predicted_feel']}")
    
    print()
    
    # Test 3: Accuracy calculation
    print("3. Testing calculate_accuracy():")
    test_data = {
        12: "cold",      # Should predict "very cold" but close
        22: "pleasant",  # Should predict "pleasant" - exact match
        33: "hot",       # Should predict "hot" - exact match
        38: "very hot"   # Should predict "very hot" - exact match
    }
    
    accuracy_result = calculate_accuracy(test_data, temp_data)
    print(f"   ✅ Accuracy: {accuracy_result['accuracy']:.1f}%")
    print(f"   ✅ Correct: {accuracy_result['correct_predictions']}/{accuracy_result['total_predictions']}")
    
    print()
    print("=" * 50)
    print("✅ All utility tests completed!")

if __name__ == "__main__":
    test_utils()
