"""
Módulo de utilidades matemáticas
Herramientas numéricas reutilizables para una red neuronal educativa hecha desde cero.

Este módulo agrupa funciones pequeñas pero importantes para:
- preprocesamiento de imágenes
- estabilidad numérica durante el entrenamiento
- impresión educativa de valores
- codificación de etiquetas
- métricas y funciones de pérdida

Todas las funciones usan únicamente NumPy.
"""

import numpy as np


def normalize_pixels(image_array):
	"""
	Convierte valores de píxeles desde el rango [0, 255] al rango [0, 1].

	¿Por qué es importante normalizar?
	- Las redes neuronales entrenan mejor cuando las entradas tienen escalas pequeñas y consistentes.
	- Evita que valores grandes dominen los gradientes.
	- Ayuda a que el descenso por gradiente sea más estable.

	Args:
		image_array: arreglo NumPy con valores de píxeles.

	Returns:
		np.ndarray: imagen normalizada como float.
	"""
	image_array = np.asarray(image_array, dtype=np.float32)
	return image_array / 255.0


def clip_values(values, min_value=-500, max_value=500):
	"""
	Recorta los valores para evitar desbordamientos numéricos.

	¿Por qué el clipping previene overflow?
	- Funciones como exp(x) crecen muy rápido.
	- Si x es demasiado grande, np.exp(x) puede producir inf.
	- Limitar el rango evita errores al calcular softmax, logs y otras operaciones.

	Args:
		values: arreglo o escalar a recortar.
		min_value: límite inferior.
		max_value: límite superior.

	Returns:
		np.ndarray: valores recortados.
	"""
	values = np.asarray(values)
	return np.clip(values, min_value, max_value)


def round_values(values, decimals=4):
	"""
	Redondea valores para impresión educativa y depuración.

	Esta función no cambia la lógica del modelo; solo hace más legible
	la inspección de valores durante el debugging.

	Args:
		values: arreglo o escalar a redondear.
		decimals: número de decimales a conservar.

	Returns:
		np.ndarray: valores redondeados.
	"""
	values = np.asarray(values)
	return np.round(values, decimals=decimals)


def one_hot_encode(label, num_classes=10):
	"""
	Convierte una etiqueta entera en un vector one-hot.

	¿Cómo funciona one-hot encoding?
	- Si la clase es 3 y hay 10 clases, el vector es:
	  [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
	- La posición de la clase correcta recibe un 1.
	- Las demás posiciones reciben 0.

	Esto es útil porque la salida de clasificación multiclase suele ser un vector
	de probabilidades, y la etiqueta debe tener la misma forma para calcular pérdidas.

	Args:
		label: entero de clase.
		num_classes: número total de clases.

	Returns:
		np.ndarray: vector one-hot de forma (num_classes, 1).
	"""
	if not isinstance(label, (int, np.integer)):
		raise TypeError("label debe ser un entero")
	if label < 0 or label >= num_classes:
		raise ValueError(f"label debe estar entre 0 y {num_classes - 1}")

	encoded = np.zeros((num_classes, 1), dtype=np.float32)
	encoded[label, 0] = 1.0
	return encoded


def _to_class_indices(values):
	"""
	Convierte etiquetas one-hot o vectores de clases en índices enteros.

	Se usa internamente para hacer calculate_accuracy más flexible.
	"""
	arr = np.asarray(values)

	if arr.ndim == 1:
		return arr.astype(int)

	if arr.ndim == 2:
		if arr.shape[0] == 1:
			return arr.flatten().astype(int)
		return np.argmax(arr, axis=0)

	raise ValueError("Formato de etiquetas no soportado")


def calculate_accuracy(predictions, targets):
	"""
	Calcula la exactitud de clasificación.

	La accuracy mide el porcentaje de predicciones correctas:
		accuracy = aciertos / total

	Puede trabajar con:
	- índices de clase: [0, 2, 1, 9]
	- vectores one-hot: shape (num_classes, m)

	Args:
		predictions: predicciones del modelo o probabilidades.
		targets: etiquetas reales.

	Returns:
		float: accuracy entre 0 y 1.
	"""
	pred_arr = np.asarray(predictions)
	target_arr = np.asarray(targets)

	# Convert predictions to class indices
	if pred_arr.size == 0:
		return 0.0

	if pred_arr.ndim == 2 and pred_arr.shape[0] > 1:
		pred_indices = np.argmax(pred_arr, axis=0)
	else:
		try:
			pred_indices = pred_arr.flatten().astype(int)
		except Exception:
			return 0.0

	# Convert targets to class indices
	try:
		target_indices = _to_class_indices(target_arr)
	except Exception:
		return 0.0

	# If either side is empty, return 0.0 instead of NaN
	if pred_indices.size == 0 or target_indices.size == 0:
		return 0.0

	# If sizes mismatch but none are empty, raise — this is a true error
	if pred_indices.shape[0] != target_indices.shape[0]:
		raise ValueError(
			f"predictions y targets deben tener la misma cantidad de muestras: "
			f"{pred_indices.shape[0]} vs {target_indices.shape[0]}"
		)

	matches = pred_indices == target_indices
	return float(np.mean(matches)) if matches.size else 0.0


def safe_log(values, epsilon=1e-12):
	"""
	Calcula el logaritmo de forma segura evitando log(0).

	¿Por qué los logaritmos pueden volverse inestables?
	- log(0) no está definido y produce -inf.
	- En cross-entropy, si una probabilidad llega a 0, la pérdida explota.
	- Agregar epsilon evita valores exactamente cero.

	Args:
		values: arreglo o escalar.
		epsilon: pequeño valor de seguridad.

	Returns:
		np.ndarray: logaritmo seguro.
	"""
	values = np.asarray(values, dtype=np.float64)
	values = np.clip(values, epsilon, None)
	return np.log(values)


def mean_squared_error(y_true, y_pred):
	"""
	Calcula el error cuadrático medio (MSE).

	Fórmula:
		MSE = mean((y_true - y_pred)^2)

	Esta es una función de pérdida educativa clásica, útil para regresión.

	Args:
		y_true: valores reales.
		y_pred: valores predichos.

	Returns:
		float: valor de MSE.
	"""
	y_true = np.asarray(y_true, dtype=np.float64)
	y_pred = np.asarray(y_pred, dtype=np.float64)
	return float(np.mean((y_true - y_pred) ** 2))


def cross_entropy_loss(y_true, y_pred, epsilon=1e-12):
	"""
	Calcula la entropía cruzada categórica de forma educativa.

	Fórmula para clasificación multiclase:
		L = -mean(sum(y_true * log(y_pred)))

	Este cálculo asume que:
	- y_true está en formato one-hot o en índices de clase
	- y_pred contiene probabilidades (por ejemplo, salida de softmax)

	La función usa safe_log para evitar log(0).

	Args:
		y_true: etiquetas reales (one-hot o índices).
		y_pred: probabilidades predichas.
		epsilon: valor mínimo para estabilidad numérica.

	Returns:
		float: pérdida de entropía cruzada.
	"""
	y_pred = np.asarray(y_pred, dtype=np.float64)
	y_pred = np.clip(y_pred, epsilon, 1.0)

	y_true_arr = np.asarray(y_true)

	# Caso 1: etiquetas one-hot con shape (num_classes, m)
	if y_true_arr.ndim == 2 and y_true_arr.shape == y_pred.shape:
		loss = -np.sum(y_true_arr * safe_log(y_pred, epsilon=epsilon)) / y_true_arr.shape[1]
		return float(loss)

	# Caso 2: etiquetas en índices, una por muestra
	if y_true_arr.ndim == 1 or (y_true_arr.ndim == 2 and y_true_arr.shape[0] == 1):
		class_indices = _to_class_indices(y_true_arr)
		m = y_pred.shape[1] if y_pred.ndim == 2 else y_pred.shape[0]

		if y_pred.ndim != 2:
			raise ValueError("y_pred debe tener forma (num_classes, m)")
		if class_indices.shape[0] != m:
			raise ValueError(
				f"Número de etiquetas ({class_indices.shape[0]}) y muestras ({m}) no coincide"
			)

		probs = y_pred[class_indices, np.arange(m)]
		loss = -np.mean(safe_log(probs, epsilon=epsilon))
		return float(loss)

	raise ValueError("Formato de y_true no soportado para cross_entropy_loss")


# Aliases útiles para compatibilidad con otros módulos del proyecto
cross_entropy = cross_entropy_loss
accuracy = calculate_accuracy


if __name__ == "__main__":
	# Ejemplos rápidos de uso
	pixels = np.array([0, 128, 255])
	print("normalize_pixels:", normalize_pixels(pixels))

	values = np.array([-1000, 0, 1000])
	print("clip_values:", clip_values(values))
	print("round_values:", round_values([1.234567, 8.765432], decimals=3))

	print("one_hot_encode:", one_hot_encode(3, num_classes=10).T)

	pred = np.array([[0.1, 0.7, 0.2], [0.9, 0.3, 0.8]])
	target = np.array([1, 0, 1])
	print("calculate_accuracy:", calculate_accuracy(pred, target))

	print("safe_log:", safe_log([1.0, 0.0, 0.5]))
	print("mean_squared_error:", mean_squared_error([1, 2], [1.5, 2.5]))

	y_true = one_hot_encode(1, 2)
	y_pred = np.array([[0.2], [0.8]])
	print("cross_entropy_loss:", cross_entropy_loss(y_true, y_pred))
