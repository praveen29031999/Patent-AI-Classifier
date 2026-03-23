from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Expanded Dataset (A tiny "Patent Library")
tech_patents = [
    "Cloud computing architecture", "Neural network optimization", 
    "High-speed microprocessor", "Quantum computing circuit",
    "Blockchain security protocol", "Autonomous vehicle sensor",
    "Distributed database system", "Encryption algorithm for data",
    "Edge computing framework", "Virtual reality interface"
] * 4 # Repeat 4 times to get 40 samples

bio_patents = [
    "CRISPR gene editing method", "Protein folding analysis",
    "Monoclonal antibody therapy", "Stem cell differentiation",
    "Vaccine delivery system", "Microbiome sequencing",
    "Biological pathway inhibitor", "Plant genomics research",
    "Enzyme catalysis reaction", "Neurodegenerative drug study"
] * 4 # Repeat 4 times to get 40 samples

texts = tech_patents + bio_patents
labels = ["tech"] * 40 + ["bio"] * 40

vectorizer = TfidfVectorizer()
x = vectorizer.fit_transform(texts)


x_train,x_test,y_train,y_test = train_test_split(x,labels,test_size=0.2,random_state = 42,stratify=labels)

model = LinearSVC()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)
print(classification_report(y_test, y_pred))
new_sentence = ["The robotic arm performs surgery using artificial intelligence"]
new_vec = vectorizer.transform(new_sentence)
print(f"Prediction: {model.predict(new_vec)}")
