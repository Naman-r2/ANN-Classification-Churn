# ANN-Classification-Churn

A small feed-forward neural network that predicts whether a bank customer will leave (churn), with a Streamlit form for trying it out. You enter a customer's details (country, age, balance, credit score and so on) and the app returns a churn probability.

## How it works

**Data.** `Churn_Modelling.csv` has 10,000 bank customers. The target column is `Exited` (1 = the customer left). `RowNumber`, `CustomerId` and `Surname` are dropped before training.

**Preprocessing** (`experiments.ipynb`):

- `Gender` is label-encoded.
- `Geography` (France, Germany, Spain) is one-hot encoded.
- The data is split 80/20 into train and test sets (`random_state=42`).
- All 12 resulting features are standardised with `StandardScaler`, fitted on the training split.

The fitted encoders and scaler are pickled so the app applies exactly the same transformations at prediction time.

**Model.** A Keras `Sequential` network:

| Layer | Units | Activation |
| --- | --- | --- |
| Dense | 64 | ReLU |
| Dense | 32 | ReLU |
| Dense (output) | 1 | Sigmoid |

2,945 parameters in total. It is trained with Adam (learning rate 0.01) and binary cross-entropy, for up to 100 epochs with early stopping on validation loss (patience 5, best weights restored). Training is also logged to TensorBoard.

**Result.** In the run saved in `experiments.ipynb`, training stopped after 13 epochs with validation accuracy around 0.86 (best validation loss 0.34). The notebook uses the 20% test split as the validation set, so there is no separate held-out score. About 80% of customers in this dataset did not churn, so accuracy on its own flatters the model a little.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit app: collects customer details and shows the churn probability |
| `experiments.ipynb` | Preprocessing, model training, saving the model and encoders |
| `prediction.ipynb` | Loads the saved model and scores one example customer |
| `Churn_Modelling.csv` | Dataset |
| `model.h5` | Trained Keras model |
| `label_encoder_gender.pkl` | Fitted `LabelEncoder` for `Gender` |
| `onehot_encoder_geography.pkl` | Fitted `OneHotEncoder` for `Geography` |
| `scaler.pkl` | Fitted `StandardScaler` |
| `requirements.txt` | Python dependencies |

## Running it

```bash
git clone https://github.com/Naman-r2/ANN-Classification-Churn.git
cd ANN-Classification-Churn

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually http://localhost:8501). The app predicts as you change the inputs: a probability above 0.5 is reported as "likely to churn".

To retrain, run `experiments.ipynb` from top to bottom. It overwrites `model.h5` and the three `.pkl` files. To look at the training curves afterwards:

```bash
tensorboard --logdir logs/fit
```

## Notes

- `requirements.txt` does not pin versions. The pickles were created with scikit-learn 1.8.0 and the notebook was run on Python 3.12; loading them with a different scikit-learn version normally works but prints a version warning.
- The numeric inputs in the app (balance, credit score, salary) start at 0, so set them to realistic values before reading the prediction.
- This is a learning project. The model has not been tuned or evaluated beyond the accuracy figure above.

## License

GPL-3.0. See [LICENSE](LICENSE).
