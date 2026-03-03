# Interactive Weather Feel Predictor 🌤️

A simple yet powerful temperature-based prediction system that tells you how the weather really feels based on the Nearest Neighbor algorithm.

## 🎯 Project Overview

This project demonstrates the concept of distance-based prediction (similar to KNN) by classifying temperature into human-friendly labels. Instead of showing just the numeric temperature (like 27°C), it predicts how the weather feels:

- **Very Cold** 🥶
- **Cold** 🧊
- **Pleasant** 😊
- **Comfortable** 😌
- **Warm** 😎
- **Hot** 🌞
- **Very Hot** 🔥

## 🧠 How It Works

### Algorithm: Nearest Neighbor Logic

The system uses a simplified version of the K-Nearest Neighbors (KNN) algorithm:

1. **Distance Calculation**: For a given input temperature, calculate the absolute difference between it and all stored temperatures
2. **Find Closest**: Select the temperature with the minimum distance
3. **Assign Label**: Return the corresponding feel label

### Training Data

| Temperature (°C) | Feel |
|-----------------|------|
| 10              | Very Cold |
| 15              | Cold |
| 20              | Pleasant |
| 25              | Comfortable |
| 30              | Warm |
| 35              | Hot |
| 40              | Very Hot |

## 📁 Project Structure

```
Interactive_Weather_Feel_Predictor/
├── main.py                 # Command-line interface with enhanced UX
├── app.py                  # Flask web application
├── predictor.py            # Core prediction algorithm
├── requirements.txt        # Python dependencies
├── README.md              # This documentation
├── dataset/
│   └── weather_feel_training.csv  # Training data
├── templates/
│   └── index.html         # Web interface template
├── utils/
│   └── helper.py          # Utility functions for analysis
└── static/                # Static files for web app
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

### Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

#### Option 1: Command-Line Interface

```bash
python main.py
```

Features:
- Interactive temperature input
- Input validation
- Personalized advice based on weather
- Continuous prediction loop
- Error handling

#### Option 2: Web Interface

```bash
python app.py
```

Then open your browser and navigate to `http://localhost:5000`

Features:
- Modern, responsive web interface
- Real-time predictions
- Visual feedback and animations
- Mobile-friendly design

## 📊 Example Usage

### Command-Line Example

```
🌤️  Welcome to Interactive Weather Feel Predictor!
🔬 Using Nearest Neighbor Algorithm for prediction
--------------------------------------------------
✅ Training data loaded with 7 temperature points

Enter today's temperature in °C (or 'q' to quit): 28

==================================================
🌡️  WEATHER FEEL PREDICTION
==================================================
📍 Temperature: 28.0°C
🎯 Feels Like: WARM
💡 Advice: 😎 Light clothing recommended.
==================================================
```

### Web Interface

1. Open `http://localhost:5000` in your browser
2. Enter a temperature (e.g., 28)
3. Click "Predict How It Feels"
4. View the result with personalized advice

## 🔧 Advanced Features

### Data Analysis Utilities

The `utils/helper.py` module provides additional functionality:

```python
from utils.helper import analyze_training_data, visualize_training_data

# Analyze training data
analysis = analyze_training_data()
print(f"Temperature range: {analysis['temperature_range']}")
print(f"Label distribution: {analysis['label_distribution']}")

# Create visualization
plot_path = visualize_training_data()
```

### Batch Predictions

```python
from utils.helper import batch_predict

temperatures = [18, 22, 27, 33]
results = batch_predict(temperatures, training_data)
```

### Export Functionality

```python
from utils.helper import export_predictions

export_predictions(results, "my_predictions.csv")
```

## 🧪 Testing the Algorithm

The system includes accuracy calculation for testing:

```python
from utils.helper import calculate_accuracy

test_data = {12: "cold", 23: "pleasant", 37: "hot"}
accuracy = calculate_accuracy(test_data, training_data)
print(f"Accuracy: {accuracy['accuracy']}%")
```

## 🔮 Future Improvements

### Planned Enhancements

- **Additional Weather Factors**: Include humidity, wind speed, and air pressure
- **Real Weather API Integration**: Connect to live weather services
- **Machine Learning Upgrade**: Implement full KNN using scikit-learn
- **Mobile App**: Create a React Native or Flutter application
- **Historical Data**: Track and analyze prediction patterns
- **Multi-language Support**: Add internationalization

### Advanced Features

- **Geographic Adaptation**: Region-specific weather patterns
- **Seasonal Adjustments**: Account for seasonal variations
- **User Preferences**: Learn from user feedback
- **Weather Alerts**: Notify about extreme conditions

## 🛠️ Technical Details

### Algorithm Complexity

- **Time Complexity**: O(n) where n is the number of training points
- **Space Complexity**: O(n) for storing training data
- **Optimization**: Currently uses simple linear search

### Dependencies

- **pandas**: Data manipulation and CSV handling
- **flask**: Web framework for the interface
- **matplotlib**: Data visualization
- **numpy**: Numerical computations

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Inspired by the simplicity of KNN algorithm
- Built as an educational tool for machine learning beginners
- Demonstrates practical applications of distance-based algorithms

## 📞 Support

For questions, suggestions, or issues:

1. Check the documentation above
2. Review the code comments
3. Create an issue in the repository

---

**🌈 Stay weather-aware and keep predicting!**
