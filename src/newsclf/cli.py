# src/newsclf/cli.py

import argparse
import joblib
import json
import os

def load_model_and_labels(model_path, labels_path):
    import joblib
    import json

    model = joblib.load(model_path)

    with open(labels_path, "r") as f:
        raw_labels = json.load(f)
        labels = {int(k): v for k, v in raw_labels.items()}
    return model, labels






def predict(text, model, labels):
    pred = model.predict([text])[0]
    prob = model.predict_proba([text])[0].max()
    return labels[pred], prob  # pred = np.int64(4)


def main():
    parser = argparse.ArgumentParser(description="News Category Classifier (TF-IDF + Logistic Regression)")
    parser.add_argument('--title', required=True, help='News title')
    parser.add_argument('--desc', default="", help='Optional description')
    parser.add_argument('--model', default="models/lr_tfidf.joblib")
    parser.add_argument('--labels', default="models/labels.json")
    
    



    args = parser.parse_args()
    text = f"{args.title} {args.desc}"

    model, labels = load_model_and_labels(args.model, args.labels)
    prediction, confidence = predict(text, model, labels)
    


    print(f"\n📢 Prediction: {prediction}")
    print(f"✅ Confidence: {confidence:.3f}\n")

if __name__ == "__main__":
    main()
