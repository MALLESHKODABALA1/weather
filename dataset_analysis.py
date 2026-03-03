#!/usr/bin/env python3
"""
Comprehensive analysis of the 350-sample weather dataset
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

def analyze_dataset():
    """Perform comprehensive analysis of the dataset"""
    
    print("📊 COMPREHENSIVE DATASET ANALYSIS")
    print("=" * 60)
    
    # Load the dataset
    try:
        df = pd.read_csv("dataset/weather_feel_dataset_350_samples.csv")
        print(f"✅ Dataset loaded successfully: {len(df)} samples")
        print()
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Basic statistics
    print("📈 BASIC STATISTICS")
    print("-" * 30)
    print(f"Total samples: {len(df)}")
    print(f"Unique temperature points: {df['temperature'].nunique()}")
    print(f"Temperature range: {df['temperature'].min()}°C to {df['temperature'].max()}°C")
    print(f"Mean temperature: {df['temperature'].mean():.2f}°C")
    print(f"Median temperature: {df['temperature'].median():.2f}°C")
    print(f"Standard deviation: {df['temperature'].std():.2f}°C")
    print()
    
    # Label distribution
    print("🏷️  LABEL DISTRIBUTION")
    print("-" * 30)
    label_counts = df['label'].value_counts()
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"{label:12}: {count:3} samples ({percentage:5.1f}%)")
    print()
    
    # Temperature ranges by label
    print("🌡️  TEMPERATURE RANGES BY LABEL")
    print("-" * 40)
    for label in sorted(df['label'].unique()):
        label_data = df[df['label'] == label]
        temp_range = f"{label_data['temperature'].min()}°C to {label_data['temperature'].max()}°C"
        temp_mean = label_data['temperature'].mean()
        print(f"{label:12}: {temp_range:15} (avg: {temp_mean:.1f}°C)")
    print()
    
    # Data density analysis
    print("📊 DATA DENSITY ANALYSIS")
    print("-" * 30)
    temp_counts = df['temperature'].value_counts().sort_index()
    print(f"Most common temperature(s):")
    max_count = temp_counts.max()
    common_temps = temp_counts[temp_counts == max_count]
    for temp, count in common_temps.items():
        print(f"  {temp}°C: {count} occurrences")
    print()
    
    print(f"Temperature coverage:")
    temp_range = df['temperature'].max() - df['temperature'].min()
    unique_temps = df['temperature'].nunique()
    coverage = (unique_temps / (temp_range + 1)) * 100  # +1 because range is inclusive
    print(f"  Range: {temp_range + 1}°C (0°C to {df['temperature'].max()}°C)")
    print(f"  Coverage: {coverage:.1f}% ({unique_temps}/{temp_range + 1} possible temperatures)")
    print()
    
    # Prediction accuracy analysis
    print("🎯 PREDICTION ACCURACY ANALYSIS")
    print("-" * 35)
    
    # Test with known values
    test_cases = [
        (2, "very cold"),
        (8, "cold"),
        (13, "pleasant"),
        (22, "comfortable"),
        (28, "warm"),
        (37, "hot"),
        (43, "very hot")
    ]
    
    from predictor import predict_label
    training_data = dict(zip(df["temperature"], df["label"]))
    
    correct = 0
    for temp, expected in test_cases:
        predicted = predict_label(temp, training_data)
        status = "✅" if predicted.lower() == expected.lower() else "❌"
        print(f"  {status} {temp:2.0f}°C: Expected '{expected}', Got '{predicted}'")
        if predicted.lower() == expected.lower():
            correct += 1
    
    accuracy = (correct / len(test_cases)) * 100
    print(f"\nOverall test accuracy: {accuracy:.1f}% ({correct}/{len(test_cases)})")
    print()
    
    # Create visualization
    print("📈 CREATING VISUALIZATION...")
    try:
        plt.figure(figsize=(14, 8))
        
        # Color map for different feelings
        colors = {
            'very cold': '#0066CC',
            'cold': '#3399FF', 
            'pleasant': '#66CC66',
            'comfortable': '#FFCC66',
            'warm': '#FF9933',
            'hot': '#FF6633',
            'very hot': '#CC0000'
        }
        
        # Create scatter plot
        for label in df['label'].unique():
            label_data = df[df['label'] == label]
            plt.scatter(label_data['temperature'], 
                       [1] * len(label_data), 
                       c=colors.get(label, '#888888'), 
                       s=50, 
                       alpha=0.6, 
                       label=f'{label} ({len(label_data)})')
        
        plt.xlabel('Temperature (°C)', fontsize=12)
        plt.title('Weather Feel Dataset - 350 Samples\nDistribution of Temperature Points by Feeling', 
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.ylim(0.5, 1.5)
        
        # Add legend
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add statistics text
        stats_text = f"Total Samples: {len(df)}\n"
        stats_text += f"Temperature Range: {df['temperature'].min()}°C to {df['temperature'].max()}°C\n"
        stats_text += f"Mean Temp: {df['temperature'].mean():.1f}°C"
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('static/dataset_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Visualization saved as 'static/dataset_analysis.png'")
        
    except Exception as e:
        print(f"❌ Error creating visualization: {e}")
    
    print()
    print("=" * 60)
    print("🎉 ANALYSIS COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    analyze_dataset()
