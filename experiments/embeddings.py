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