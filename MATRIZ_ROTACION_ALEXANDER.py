import cv2
import numpy as np

def nada(x):
    pass

def dibujar_matriz(frame, matriz, titulo, x, y, color_numeros):
    """Función auxiliar para dibujar matrices 3x3 ordenadas en la pantalla"""
    cv2.putText(frame, titulo, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for i in range(3):
        texto_fila = f"[ {matriz[i,0]: 6.2f}   {matriz[i,1]: 6.2f}   {matriz[i,2]: 6.2f} ]"
        cv2.putText(frame, texto_fila, (x, y + 25 + (i * 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_numeros, 2)

def main():
    # Configurar la ventana 
    cv2.namedWindow('Simulador Matematico de Euler')
    
    cv2.createTrackbar('Pitch (X) ', 'Simulador Matematico de Euler', 180, 360, nada)
    cv2.createTrackbar('Yaw (Y) ',   'Simulador Matematico de Euler', 180, 360, nada)
    cv2.createTrackbar('Roll (Z) ',  'Simulador Matematico de Euler', 180, 360, nada)

    # Geometría 3D (Ejes y Cubo)
    escala = 150
    puntos_3d = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], # Origen y Ejes X, Y, Z
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5], [0.5, 0.5,  0.5], [-0.5, 0.5,  0.5]
    ]) * escala

    aristas_cubo = [
        (4,5), (5,6), (6,7), (7,4),       
        (8,9), (9,10), (10,11), (11,8),   
        (4,8), (5,9), (6,10), (7,11)      
    ]

    # Parámetros de Cámara Virtual
    focal_length = 600   
    cx, cy = 350, 450    # Centro del dibujo desplazado a la izquierda
    distancia_z = 500    

    while True:
        # Lienzo negro gigante
        frame = np.zeros((800, 1200, 3), dtype=np.uint8)

        # Leer ángulos [-180 a 180]
        ang_x = cv2.getTrackbarPos('Pitch (X) ', 'Simulador Matematico de Euler') - 180
        ang_y = cv2.getTrackbarPos('Yaw (Y) ',   'Simulador Matematico de Euler') - 180
        ang_z = cv2.getTrackbarPos('Roll (Z) ',  'Simulador Matematico de Euler') - 180

        # Convertir a radianes para los Senos y Cosenos
        rx, ry, rz = np.radians(ang_x), np.radians(ang_y), np.radians(ang_z)

        # CALCULAR LAS 3 MATRICES INDEPENDIENTES 
        Rx = np.array([
            [1, 0, 0], 
            [0, np.cos(rx), -np.sin(rx)], 
            [0, np.sin(rx), np.cos(rx)]
        ])
                       
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry)], 
            [0, 1, 0], 
            [-np.sin(ry), 0, np.cos(ry)]
        ])
                       
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0], 
            [np.sin(rz), np.cos(rz), 0], 
            [0, 0, 1]
        ])

        # Multiplicación final
        R = Rz @ Ry @ Rx

        # Proyectar puntos 3D a la pantalla
        puntos_2d = []
        for p in puntos_3d:
            p_rotado = R @ p
            z_real = p_rotado[2] + distancia_z
            if z_real < 1: z_real = 1 
            
            x_pixel = int((p_rotado[0] * focal_length) / z_real + cx)
            y_pixel = int((p_rotado[1] * focal_length) / z_real + cy)
            puntos_2d.append((x_pixel, y_pixel))

        # Dibujar Cubo y Ejes
        for a, b in aristas_cubo:
            cv2.line(frame, puntos_2d[a], puntos_2d[b], (100, 100, 100), 2)

        origen = puntos_2d[0]
        cv2.line(frame, origen, puntos_2d[1], (0, 0, 255), 4) # X -> ROJO
        cv2.line(frame, origen, puntos_2d[2], (0, 255, 0), 4) # Y -> VERDE
        cv2.line(frame, origen, puntos_2d[3], (255, 0, 0), 4) # Z -> AZUL

       
        # DIBUJAR CÁLCULOS EN PANTALLA
       
        cv2.putText(frame, "SIMULADOR ALEXANDER", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "Matematicas", (750, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.line(frame, (700, 0), (700, 800), (100, 100, 100), 2) # Línea divisoria

        # Mostrar Rx
        dibujar_matriz(frame, Rx, f"1. Matriz Rx (Pitch / Rojo) = {ang_x} grados:", 750, 100, (0, 0, 255))
        
        # Mostrar Ry
        dibujar_matriz(frame, Ry, f"2. Matriz Ry (Yaw / Verde) = {ang_y} grados:", 750, 250, (0, 255, 0))
        
        # Mostrar Rz
        dibujar_matriz(frame, Rz, f"3. Matriz Rz (Roll / Azul) = {ang_z} grados:", 750, 400, (255, 0, 0))
        
        # Ecuación de Multiplicación
        cv2.putText(frame, "Multiplicacion: R_final = Rz * Ry * Rx", (750, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Mostrar R final
        dibujar_matriz(frame, R, "Matriz de Rotacion Resultante:", 750, 610, (0, 255, 255))

        # ========================================================

        # Mostrar el frame
        cv2.imshow('Simulador Matematico de Euler', frame)

        if cv2.waitKey(15) & 0xFF == 27: # ESC para salir
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()