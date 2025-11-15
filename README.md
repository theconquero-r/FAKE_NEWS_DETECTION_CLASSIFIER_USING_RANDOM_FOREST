Fake News Detection using Machine Learning
A Complete NLP Pipeline with Preprocessing, Vectorization & Random Forest Classifier

This project builds a Fake News Classifier that predicts whether a news article is Real or Fake using Natural Language Processing (NLP) and Machine Learning techniques.

The model is trained on the WELFake Dataset, which contains over 72,000+ news samples, each with a title, text, and label.

 Project Highlights

✔ Full end-to-end text preprocessing pipeline
✔ Slang expansion using custom slang dictionary
✔ Emoji removal, stopword removal, HTML cleaning
✔ CountVectorizer for TF counts (max_features=5000 per column)
✔ Combined feature space using sparse hstack
✔ Random Forest Classifier (parallel processing enabled)
✔ 96% accuracy on test set
✔ Easy-to-use predict_fake_news() function for custom predictions

📂 Dataset Used
WELFake_Dataset.csv

title → News title

text → News body

label →

1 → Fake

0 → Real

slang.csv

Used to expand short forms like:

u → you  
idk → I don't know  
imo → in my opinion  

🛠️ Tech Stack
Category	Libraries/Tools
Core Python	numpy, pandas, string, re
Visualization	matplotlib, seaborn
NLP	sklearn, nltk
Parallel Apply	swifter
ML Model	RandomForestClassifier
Sparse Matrix Ops	scipy.sparse
🔧 Preprocessing Steps

The preprocess_text() function performs:

1️⃣ Convert to lowercase
2️⃣ Remove:

URLs

Emails

Mentions (@user)

Hashtags (#topic)

HTML tags

Numbers

Emojis

Punctuation

3️⃣ Expand Slang

Using slang.csv dictionary.

4️⃣ Remove Stopwords

Using nltk.corpus.stopwords.

5️⃣ Final Cleaned Text Returned

This makes raw text model-friendly.

💡 Vectorization Approach

We vectorize title and text separately:

CountVectorizer(max_features=5000)


Then combine the vectors:

X = hstack([title_vec, text_vec])


This gives the model 10,000-dimensional sparse features.

🌲 Model Used: Random Forest Classifier
Parameters:
RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    oob_score=True
)


n_jobs=-1 → Uses all CPU cores (fast!)

verbose=2 → Shows tree building progress

oob_score=True → Internal validation score

📊 Model Performance
✔ Accuracy: 96%
✔ Precision, Recall, F1 (Both Classes): 96–97%

The model performs strongly due to:

Large dataset

Clean preprocessing

Strong tokenizer (CountVectorizer)

Parallel Random Forest

🔮 Prediction Function

Use the trained model to classify new articles:

def predict_fake_news(title, text):
    title = preprocess_text(title)
    text = preprocess_text(text)
    
    title_vec = vectorizers['title'].transform([title])
    text_vec = vectorizers['text'].transform([text])
    
    x = hstack([title_vec, text_vec])
    pred = rf.predict(x)

    return "Fake News" if pred[0] == 1 else "Real News"

Example:
Title = "Kenya election board head: Elections go ahead tomorrow"
Text = "NAIROBI (Reuters)..."
print(predict_fake_news(Title, Text))


Output:

Real News

🧪 Testing with a Fake Article
Title = "Obama agrees to lead Muslim news network..."
Text = "Liberals like to use the term..."
print(predict_fake_news(Title, Text))


Output:

Fake News

🗂️ Project Folder Structure
└── Fake News Detection/
    ├── WELFake_Dataset.csv
    ├── slang.csv
    ├── model.ipynb / main.py
    ├── README.md
    ├── requirements.txt

📦 Installation
pip install numpy pandas seaborn matplotlib scikit-learn nltk swifter scipy


Download stopwords once:

import nltk
nltk.download('stopwords')

🤖 Future Improvements

⬜ Use TF-IDF instead of CountVectorizer
⬜ Try Word Embeddings (Word2Vec, GloVe, FastText)
⬜ Switch to deep learning (LSTM / BERT)
⬜ Deploy using Flask / Streamlit
⬜ Optimize hyperparameters with RandomizedSearchCV

🏁 Conclusion

This project demonstrates a full NLP + ML pipeline for fake news detection, achieving 96% accuracy with a clean design and extensible architecture.

It is suitable for:

College projects

Research

Real-world fake news filtering demos

Portfolio enhancement