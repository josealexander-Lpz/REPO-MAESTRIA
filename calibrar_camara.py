import numpy as np
import cv2
import pickle

# Configuración del tablero
nx = 8
ny = 6

# Preparar los puntos del objeto en el espacio 3D
objp = np.zeros((nx * ny, 3), np.float32)
objp[:,:2] = np.mgrid[0:nx, 0:ny].T.reshape(nx * ny, 2)

obj_points = [] # Almacenará los puntos 3D en el mundo real
img_points = [] # Almacenará los puntos 2D en el plano de la imagen

# Fase de Captura en Vivo
# Iniciar la cámara 
cap = cv2.VideoCapture(0)

print(" INSTRUCCIONES ")
print("1. Muestra el tablero de ajedrez a la cámara.")
print("2. Presiona 'c' para CAPTURAR la posición actual.")
print("3. Presiona 'q' para TERMINAR la captura y procesar la calibración.")

capturadas = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al leer la cámara.")
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Buscar las esquinas
    retval, corners = cv2.findChessboardCorners(gray, (nx, ny), None)
    
    display_frame = frame.copy()
    
    # Si encuentra el patrón, dibujarlo para guiar visualmente
    if retval:
        cv2.drawChessboardCorners(display_frame, (nx, ny), corners, retval)
        
    # Mostrar el contador de capturas en la pantalla
    cv2.putText(display_frame, f"Capturadas: {capturadas} (Presiona 'c' para guardar, 'q' para calibrar)", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.imshow('Fase 1: Captura de datos', display_frame)
    
    # Leer el teclado
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('c'):
        if retval: # Solo guarda si las esquinas están visibles
            obj_points.append(objp)
            img_points.append(corners)
            capturadas += 1
            print(f"¡Imagen {capturadas} capturada correctamente!")
        else:
            print("No se detecta el tablero por completo. Ajusta la posición.")
            
    elif key == ord('q'):
        break

# Cerrar la ventana de captura
cv2.destroyWindow('Fase 1: Captura de datos')


# Fase de Calibración

if capturadas > 0:
    print(f"\nCalculando parámetros con {capturadas} imágenes.")
    
    I_size = (gray.shape[1], gray.shape[0])
    
    # Calibrar
    retval, M, coefs_dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, I_size, None, None)
    
    print("\n¡Calibración exitosa!")
    print("Matriz de cámara (M):\n", np.round(M, 3))
    print("\nCoeficientes de distorsión:\n", np.round(coefs_dist, 3))
    
    # Guardar los parámetros
    with open("camera_params_webcam.p", "wb") as f:
        pickle.dump({"M": M, "coefs_dist": coefs_dist}, f)
        
    print("\nParámetros guardados. Iniciando transmisión en vivo corregida...")
    print("Presiona 'q' en la nueva ventana para salir completamente.")

   
    # Fase de Visualización en Vivo (Corrección)
  
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Aplicar la corrección a cada frame en tiempo real
        undistorted_frame = cv2.undistort(frame, M, coefs_dist, None)
        
        # Unir ambas imágenes (original y corregida) lado a lado para comparar
        combined = np.hstack((frame, undistorted_frame))
        
        # Poner títulos
        cv2.putText(combined, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(combined, "Sin Distorsion", (frame.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Original vs Calibrada', combined)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
else:
    print("\nNo se capturaron imágenes. Calibración abortada.")

# Liberar la cámara y cerrar todo
cap.release()
cv2.destroyAllWindows()