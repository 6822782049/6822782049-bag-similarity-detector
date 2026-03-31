import numpy as np
from src.embedding import get_embedding
from src.search import build_index, search
from PIL import Image

images = [
    "data/original/bag1.jpg",
    "data/dupe/bag2.jpg"
]

# Create embeddings
embeddings = []
for img in images:
    embeddings.append(get_embedding(img))

embeddings = np.array(embeddings).astype('float32')

# Build FAISS index
index = build_index(embeddings)

# Query with first image
query = get_embedding("data/original/bag1.jpg").astype('float32')

distances, indices = search(index, query, k=2)

print("\n=== RESULTS ===")

for i, idx in enumerate(indices[0]):
    print(f"Image: {images[idx]}")
    print(f"Distance: {distances[0][i]}\n")
    Image.open(images[idx]).show()

# Simple decision
if distances[0][1] < 50:
    print("VERY SIMILAR (possible copy)")
elif distances[0][1] < 100:
    print("SOME SIMILARITY")
else:
    print("DIFFERENT DESIGN")