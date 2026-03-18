# End-to-End Fake News Detection

This project builds a simple machine learning model to classify news titles as **fake** or **real**.
It uses a Naive Bayes model with bag-of-words features and provides a Streamlit interface for testing predictions.

## Project Structure
- fake_news.py: trains the model and starts the Streamlit app
- fake_news_Detction.ipynb: notebook version for exploration
- fake_or_real_news.csv: dataset file used for training

## How to Run
1. Install required packages:
   ```bash
   pip install pandas numpy scikit-learn streamlit
   ```
2. Run the app:
   ```bash
   streamlit run fake_news.py
   ```
3. Enter a news title in the app and view the predicted label.

## Notes
- Keep the CSV file in the same folder as fake_news.py.
- The current model is trained on the `title` column from the dataset.
