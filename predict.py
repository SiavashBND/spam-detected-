import argparse
import joblib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model.joblib")
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    clf = joblib.load(args.model)
    pred = clf.predict([args.text])[0]
    proba = None

    # اگر مدل probability داشته باشه:
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba([args.text])[0]

    print("Prediction:", pred)
    if proba is not None:
        print("Probabilities:", proba)

if __name__ == "__main__":
    main()
