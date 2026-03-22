import json #used to read json dataset
import random #used to pick a random response
import nltk #basic text processing 
from nltk.stem import WordNetLemmatizer #converts words into their base format

from sklearn.feature_extraction.text import TfidfVectorizer #text into important numerical values
from sklearn.linear_model import LogisticRegression #ML algo for classification
from sklearn.pipeline import Pipeline #combine multiple steps into clean algo
from sklearn.preprocessing import LabelEncoder #converts text into numbers
import pickle #save and load the model for reuse

#Download NLP resources (NLP helps computers understand text and speech the way humans do.)
nltk.download('punkt') #for tokenization (sentences to words)
nltk.download('wordnet')
nltk.download('punkt_tab')
lemmatizer = WordNetLemmatizer()

#load data
with open("intents.json") as file:
    data = json.load(file)
    
sentences = [] #what user says (input)
labels = [] #what it means (output)

#sentence at  i belongs to label at i

# From intents.json:

# {tag:"greetings",
#  patterns : ["Hi","Hello"]
# }

# after processing:

# sentences = ["hi","hello","where is my order"]
# labels = ["greeting","greeting","order_status"]

#preparing data - cleaning the sentences and their intents labels for training 

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        tokens = nltk.word_tokenize(pattern.lower())
        tokens = [lemmatizer.lemmatize(word) for word in tokens]
        sentences.append(" ".join(tokens))
        labels.append(intent["tag"])

#encode labels
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)
# print(label_encoder.classes_)
# print(encoded_labels)

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(sentences)

# print(tfidf.get_feature_names_out())
#These are the words from which the model actually learns from

#to see the exact converted numbers adter TFIDF - each row is one sentence, each column is one word
# print(X.toarray())

#Create ML Pipeline - Chains steps together cleanly
model = Pipeline([
    ("tfidf",TfidfVectorizer()), #to convert X variable into numbers
    ("classifier",LogisticRegression())
])

#Train model
model.fit(sentences, encoded_labels)
#learns relationship between words and intent

#save model and label encoder
with open("chatbot_model.pkl","wb") as file:
    pickle.dump(model, file)

with open("label_encoder.pkl","wb") as file:
    pickle.dump(label_encoder, file)

print("Model trained and saved successfully!")

probs = model.predict_proba(["i want a refund"])
print(probs)

print(label_encoder.classes_)

#-------------------------------------------------------------------------------------------------

#import pickle
#import json
#import random
#import nltk
#from nltk.stem import WordNetLemmatizer

# nltk.download('punkt') 
# nltk.download('wordnet')

# lemmatizer = WordNetLemmatizer()

#load model and encoder that we saved earlier
with open("chatbot_model.pkl","rb") as file:
    model = pickle.load(file)

with open("label_encoder.pkl", "rb") as file:
    label_encoder = pickle.load(file)

with open("intents.json") as file:
    intents = json.load(file)

def chatbot_response(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    processed_text = " ".join(tokens)

    prediction = model.predict([processed_text])[0]
    tag = label_encoder.inverse_transform([prediction])[0]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
        
while True:
    user_input = input("You : ")
    if user_input.lower() == "quit":
        break
    print("Bot : ",chatbot_response(user_input))


