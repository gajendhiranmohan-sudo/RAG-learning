import numpy as np

A = np.array([1, 2, 6])
B = np.array([1, 2, 6])

# Dot product
dot_product = np.dot(A, B)

# Magnitudes
magnitude_A = np.linalg.norm(A)
magnitude_B = np.linalg.norm(B)

# Cosine similarity
cosine_similarity = dot_product / (magnitude_A * magnitude_B)

# Angle in degrees
angle = np.degrees(np.arccos(cosine_similarity))

print("Dot Product:", dot_product)
print("Cosine Similarity:", round(cosine_similarity, 4))
print("Angle:", round(angle, 2))


a = np.array([3.0, 4.0])

normalized = a / np.linalg.norm(a)

print(normalized)
print(np.linalg.norm(normalized))

import numpy as np

vector = np.array([3, 4])

# Calculate magnitude
magnitude = np.linalg.norm(vector)

# L2 normalization
normalized_vector = vector / magnitude

print("Original vector:", vector)
print("Original magnitude:", magnitude)

print("Normalized vector:", normalized_vector)
print("New magnitude:", np.linalg.norm(normalized_vector))