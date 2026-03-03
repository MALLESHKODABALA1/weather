def predict_label(temp, data):
    closest_temp = min(data.keys(), key=lambda x: abs(x - temp))
    return data[closest_temp]
