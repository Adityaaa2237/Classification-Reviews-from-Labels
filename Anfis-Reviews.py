import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import gensim
from gensim.models import Word2Vec
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.decomposition import PCA

Data = pd.read_excel("reviews and labels1.xlsx")

data = Data.sample(frac=1, random_state=42).reset_index(drop=True)

# Preprocessing
stopwords = ['dan', 'adalah', 'sangat', 'yang']
filtered_data = []

for review in data['Review']:
    temp = []
    for word in review.lower().split():
        # Menghapus karakter non-alfabet, seperti angka dan tanda baca
        word = ''.join(e for e in word if e.isalnum())
        if word and word not in stopwords:  # Pastikan word tidak kosong dan tidak ada di stopwords
            temp.append(word)
    filtered_data.append(temp)

reviews = filtered_data 

# Membagi data menjadi ulasan dan label
reviews = filtered_data
labels = data['Label'].tolist()

# Latih model Word2Vec
model = Word2Vec(sentences=reviews, vector_size=300, window=5, min_count=1, sg=0)  # 300 dimensi, window=5

# Menyimpan model
model.save("word2vec_model.gensim")

# Memuat model Word2Vec yang telah disimpan
model = Word2Vec.load("word2vec_model.gensim")

# Mengakses model yang telah dilatih
word_vectors = model.wv

# Cek vektor untuk kata tertentu
print(word_vectors['gopay'])

def review_to_vector(review, model):
    vector = np.zeros(300)  # Vektor kosong berukuran 300
    word_count = 0
    for word in review:
        if word in model.wv:
            vector += model.wv[word]
            word_count += 1
    if word_count > 0:
        vector /= word_count  # Ambil rata-rata vektor kata
    return vector

# Fungsi Membership Segitiga
def triangular_membership(x, a, b, c):
    """ Fungsi Membership Segitiga: a, b, c adalah titik segitiga """
    if x < a or x > c:
        return 0
    elif a <= x <= b:
        return (x - a) / (b - a)
    elif b <= x <= c:
        return (c - x) / (c - b)

# Fungsi Inferensi Fuzzy
def fuzzy_inference(membership_x1, membership_x2):
    """ Inferensi fuzzy berdasarkan aturan-aturan fuzzy """
    rule1 = min(membership_x1[0], membership_x2[0])
    rule2 = min(membership_x1[0], membership_x2[1])
    rule3 = min(membership_x1[1], membership_x2[0])
    rule4 = min(membership_x1[1], membership_x2[1])
    rule5 = min(membership_x1[2], membership_x2[0])
    rule6 = min(membership_x1[2], membership_x2[1])  

    rule_sum = rule1 + rule2 + rule3 + rule4 + rule5 + rule6
    if rule_sum != 0:
        output = (rule1 * 0 + rule2 * 1 + rule3 * 1 + rule4 * 2 + rule5 * 2 + rule6 * 1) / rule_sum
    else:
        output = 0
    return output

# Fungsi untuk menghitung keanggotaan input
def calculate_membership(x1, x2):
    """ Fungsi untuk menghitung keanggotaan dari x1 dan x2 """
    membership_x1 = [
        triangular_membership(x1, 0, 0, 5),  # low
        triangular_membership(x1, 0, 5, 10), # medium
        triangular_membership(x1, 5, 10, 10) # high
    ]

    # Keanggotaan untuk x2 (low, medium, high)
    membership_x2 = [
        triangular_membership(x2, 0, 0, 5),  # low
        triangular_membership(x2, 0, 5, 10), # medium
        triangular_membership(x2, 5, 10, 10) # high
    ]

    return membership_x1, membership_x2

# Fungsi ANFIS (Training)
def anfis_classification(X_train, y_train, epochs=100, lr=0.01):
    n_rules = 6  # Jumlah aturan (rules)
    w = np.random.randn(n_rules)  # Bobot aturan
    theta = np.random.randn(n_rules)  # Bias aturan

    for epoch in range(epochs):
        total_error = 0
        for i in range(X_train.shape[0]):
            x1, x2 = X_train[i]
            target = y_train[i]

            # Menghitung keanggotaan
            membership_x1, membership_x2 = calculate_membership(x1, x2)

            # Inferensi fuzzy
            fuzzy_output = fuzzy_inference(membership_x1, membership_x2)

            # Menghitung error
            error = target - fuzzy_output
            total_error += error ** 2

            # Pembaruan bobot
            w_grad = -2 * error * fuzzy_output
            theta_grad = -2 * error * (fuzzy_output - target)

            w -= lr * w_grad
            theta -= lr * theta_grad

        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs}, Error: {total_error}")

    return w, theta

# Fungsi prediksi dengan ANFIS (modified)
def predict(X_test, w, theta):
    predictions = []
    for x in X_test:
        membership_x1, membership_x2 = calculate_membership(x[0], x[1])
        fuzzy_output = fuzzy_inference(membership_x1, membership_x2)
        prediction = int(fuzzy_output >= 0.5)
        predictions.append(prediction)
    return np.array(predictions)

#Klasifiaksi anfis
Data = pd.read_excel("reviews and labels1.xlsx")

data = Data.sample(frac=1, random_state=42).reset_index(drop=True)
print("data :", data)

word_vectors = model.wv

def word2vec_embed(review, word_vectors):
    vector = np.zeros(300)  # Vektor kosong berukuran 300
    word_count = 0
    for word in review.split():
        if word in word_vectors:
            vector += word_vectors[word]
            word_count += 1
    if word_count > 0:
        vector /= word_count
    return vector

X = np.array([word2vec_embed(review, word_vectors) for review in data['Review']])
y = data['Label'].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply PCA to reduce dimensionality to 2
pca = PCA(n_components=2)  # Reduce to 2 dimensions for ANFIS
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

# Train the ANFIS model
w, theta = anfis_classification(X_train, y_train, epochs=100, lr=0.01)

# Predict using the trained model
y_pred = predict(X_test, w, theta)
y_pred = (y_pred >= 0.5).astype(int)

print("y_test shape:", y_test.shape)
print("y_pred shape:", y_pred.shape)

# Pastikan keduanya memiliki ukuran yang sama
print("Unique values in y_pred:", np.unique(y_pred))
print("Unique values in y_test:", np.unique(y_test))

# Cek tipe data
print("Type of y_pred:", type(y_pred))
print("Type of y_test:", type(y_test))

# Menampilkan Confusion Matrix dan Classification Report
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))