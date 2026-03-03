import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def welcome_message():
    """Print welcome message"""
    print("Welcome to Interactive Weather Feel Predictor 🌤️")

def analyze_training_data(csv_path="dataset/weather_feel_dataset_350_samples.csv"):
    """Analyze the training dataset and return insights"""
    try:
        data = pd.read_csv(csv_path)
        
        analysis = {
            'total_entries': len(data),
            'temperature_range': {
                'min': data['temperature'].min(),
                'max': data['temperature'].max(),
                'mean': data['temperature'].mean()
            },
            'unique_labels': data['label'].nunique(),
            'label_distribution': data['label'].value_counts().to_dict(),
            'temperature_intervals': []
        }
        
        # Calculate temperature intervals between consecutive points
        temps = sorted(data['temperature'])
        for i in range(1, len(temps)):
            analysis['temperature_intervals'].append(temps[i] - temps[i-1])
        
        analysis['avg_interval'] = np.mean(analysis['temperature_intervals'])
        
        return analysis
        
    except Exception as e:
        print(f"Error analyzing data: {e}")
        return None

def visualize_training_data(csv_path="dataset/weather_feel_dataset_350_samples.csv", save_path="static/temperature_plot.png"):
    """Create a visualization of the training data"""
    try:
        data = pd.read_csv(csv_path)
        
        plt.figure(figsize=(10, 6))
        
        # Create color map for different feelings
        colors = {
            'very cold': '#0066CC',
            'cold': '#3399FF', 
            'pleasant': '#66CC66',
            'comfortable': '#FFCC66',
            'warm': '#FF9933',
            'hot': '#FF6633',
            'very hot': '#CC0000'
        }
        
        # Plot each temperature point with its corresponding color
        for _, row in data.iterrows():
            color = colors.get(row['label'], '#888888')
            plt.scatter(row['temperature'], 1, c=color, s=200, alpha=0.7, label=row['label'])
        
        # Customize the plot
        plt.xlabel('Temperature (°C)', fontsize=12)
        plt.title('Weather Feel Training Data', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.ylim(0.5, 1.5)
        
        # Add legend without duplicates
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys(), bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
        
    except Exception as e:
        print(f"Error creating visualization: {e}")
        return None

def export_predictions(predictions, filename="predictions.csv"):
    """Export predictions to CSV file"""
    try:
        df = pd.DataFrame(predictions)
        df.to_csv(filename, index=False)
        print(f"Predictions exported to {filename}")
        return True
    except Exception as e:
        print(f"Error exporting predictions: {e}")
        return False

def batch_predict(temperatures, training_data):
    """Make predictions for multiple temperatures"""
    from predictor import predict_label
    
    results = []
    for temp in temperatures:
        try:
            feel = predict_label(temp, training_data)
            results.append({
                'temperature': temp,
                'predicted_feel': feel
            })
        except Exception as e:
            results.append({
                'temperature': temp,
                'predicted_feel': f'Error: {str(e)}'
            })
    
    return results

def calculate_accuracy(test_data, training_data):
    """Calculate prediction accuracy (for testing purposes)"""
    from predictor import predict_label
    
    correct = 0
    total = len(test_data)
    
    for temp, actual_feel in test_data.items():
        predicted_feel = predict_label(temp, training_data)
        if predicted_feel.lower() == actual_feel.lower():
            correct += 1
    
    accuracy = (correct / total) * 100 if total > 0 else 0
    return {
        'accuracy': accuracy,
        'correct_predictions': correct,
        'total_predictions': total
    }
