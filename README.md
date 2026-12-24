# Next Word Prediction

This project predicts the next words of a sentence with an LSTM language model trained on Sherlock Holmes text. A Streamlit app generates continuations from seed text.

## Dataset

Sherlock Holmes text (not included).

## Results

Final training accuracy 0.397.

Note: the model learns from a limited Sherlock Holmes text, and a sentence often has many valid next words, so accuracy stays low.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Live demo: https://huggingface.co/spaces/selimyildirim18/Sherlock-Next-Word-Prediction
