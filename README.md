# SMS Spam Classifier 📩

An NLP and Machine Learning-based web application that classifies SMS messages as **Spam** or **Ham (Not Spam)** using Multinomial Naive Bayes and TF-IDF vectorization.

The application uses NLTK for text preprocessing and Streamlit to provide an interactive interface for real-time SMS classification.

## 🚀 Project Overview

The SMS Spam Classifier helps identify unwanted or promotional messages by analyzing their textual content.

The project follows a machine learning pipeline that includes:
- Text preprocessing and cleaning.
- Stop-word removal and stemming.
- Feature extraction using TF-IDF.
- Model training using Multinomial Naive Bayes.
- Real-time spam prediction through a Streamlit web application.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data handling |
| NLTK | Text preprocessing |
| Scikit-learn | Machine Learning and TF-IDF |
| Multinomial Naive Bayes | Classification algorithm |
| Streamlit | Web application |
| Pickle | Model and vectorizer serialization |

## ⚙️ Machine Learning Workflow

1. **Text Preprocessing**
   - Convert text into lowercase.
   - Remove punctuation.
   - Tokenize text.
   - Remove stop words using NLTK.
   - Apply stemming using Porter Stemmer.

2. **Feature Extraction**
   - Use `TfidfVectorizer` to convert text into numerical features.
   - Configure the vectorizer with a maximum of 3,000 features.

3. **Model Training**
   - Train a Multinomial Naive Bayes classifier.
   - Save the trained model and TF-IDF vectorizer using Pickle.

4. **Prediction**
   - Accept SMS text through the Streamlit interface.
   - Apply the same preprocessing and vectorization pipeline.
   - Predict whether the message is Spam or Ham.

## 📂 Project Structure

```text
sms-spam-classifier/
│
├── app.py                 # Streamlit web application
├── train.py               # Model training script
├── model.pkl              # Trained ML model
├── vectorizer.pkl         # Saved TF-IDF vectorizer
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

*Note: The dataset is used by the training script and should be available at the path configured in `train.py`.*

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Aishu1284/sms-spam-classifier.git
```

### 2. Navigate to the Project Directory

```bash
cd sms-spam-classifier
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the Model

```bash
python train.py
```

This generates the serialized model and vectorizer files required by the application.

### 6. Run the Stream
