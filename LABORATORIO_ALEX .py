import cv2
import numpy as np
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
from numba import njit
import math

# FUNDAMENTOS
@njit
def convertir_grises_manual(img_color):
    alto, ancho, _ = img_color.shape 
    img_gris = np.zeros((alto, ancho), dtype=np.uint8) 
    for i in range(alto):
        for j in range(ancho):
            b = img_color[i, j, 0]
            g = img_color[i, j, 1]
            r = img_color[i, j, 2]
            img_gris[i, j] = int(0.299 * r + 0.587 * g + 0.114 * b)
    return img_gris

@njit
def invertir_manual(img_gris):
    alto, ancho = img_gris.shape
    img_inv = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            img_inv[i, j] = 255 - img_gris[i, j]
    return img_inv

@njit
def trans_espejo_horizontal(img_gris):
    alto, ancho = img_gris.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            img_res[i, j] = img_gris[i, ancho - 1 - j]
    return img_res

@njit
def trans_espejo_vertical(img_gris):
    alto, ancho = img_gris.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            img_res[i, j] = img_gris[alto - 1 - i, j]
    return img_res

@njit
def binarizar_y_contar_manual(img_gris, umbral):
    alto, ancho = img_gris.shape
    img_bin = np.zeros((alto, ancho), dtype=np.uint8)
    blancos = 0
    negros = 0
    for i in range(alto):
        for j in range(ancho):
            if img_gris[i, j] >= umbral: 
                img_bin[i, j] = 255      
                blancos += 1             
            else:                        
                img_bin[i, j] = 0        
                negros += 1              
    return img_bin, blancos, negros

@njit
def cuantizar_manual(img_gris, bits):
    alto, ancho = img_gris.shape
    img_cuantizada = np.zeros((alto, ancho), dtype=np.uint8)
    if bits == 8:
        for i in range(alto):
            for j in range(ancho):
                img_cuantizada[i, j] = img_gris[i, j]
        return img_cuantizada
    if bits == 1:
        for i in range(alto):
            for j in range(ancho):
                if img_gris[i, j] >= 128: img_cuantizada[i, j] = 255
                else: img_cuantizada[i, j] = 0
        return img_cuantizada

    niveles = 2 ** bits            
    tamano_escalon = 256 / niveles 
    for i in range(alto):
        for j in range(ancho):
            pixel = img_gris[i, j]
            img_cuantizada[i, j] = int((pixel // tamano_escalon) * tamano_escalon)
    return img_cuantizada

@njit
def ordenar_burbuja(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:      
                temp = arr[j]          
                arr[j] = arr[j+1]
                arr[j+1] = temp
    return arr

# FILTROS ESPACIALES
@njit
def filtro_vecindad_manual(img_gris, tipo_filtro, vecinos):
    alto, ancho = img_gris.shape
    img_filtrada = np.zeros((alto, ancho), dtype=np.uint8)
    arr4 = np.zeros(5, dtype=np.uint8) 
    arr8 = np.zeros(9, dtype=np.uint8) 
    
    for i in range(1, alto - 1):
        for j in range(1, ancho - 1):
            if tipo_filtro == 0: 
                if vecinos == 4:
                    suma = int(img_gris[i, j]) + int(img_gris[i-1, j]) + int(img_gris[i+1, j]) + \
                           int(img_gris[i, j-1]) + int(img_gris[i, j+1])
                    img_filtrada[i, j] = suma // 5
                else: 
                    suma = int(img_gris[i-1, j-1]) + int(img_gris[i-1, j]) + int(img_gris[i-1, j+1]) + \
                           int(img_gris[i,   j-1]) + int(img_gris[i,   j]) + int(img_gris[i,   j+1]) + \
                           int(img_gris[i+1, j-1]) + int(img_gris[i+1, j]) + int(img_gris[i+1, j+1])
                    img_filtrada[i, j] = suma // 9
            elif tipo_filtro == 1: 
                if vecinos == 4:
                    arr4[0], arr4[1], arr4[2], arr4[3], arr4[4] = img_gris[i, j], img_gris[i-1, j], img_gris[i+1, j], img_gris[i, j-1], img_gris[i, j+1]
                    img_filtrada[i, j] = ordenar_burbuja(arr4)[2] 
                else: 
                    arr8[0], arr8[1], arr8[2] = img_gris[i-1, j-1], img_gris[i-1, j], img_gris[i-1, j+1]
                    arr8[3], arr8[4], arr8[5] = img_gris[i,   j-1], img_gris[i,   j], img_gris[i,   j+1]
                    arr8[6], arr8[7], arr8[8] = img_gris[i+1, j-1], img_gris[i+1, j], img_gris[i+1, j+1]
                    img_filtrada[i, j] = ordenar_burbuja(arr8)[4] 
                    
    valor_marco = 0 
    for i in range(alto):
        img_filtrada[i, 0] = valor_marco       
        img_filtrada[i, ancho-1] = valor_marco 
    for j in range(ancho):
        img_filtrada[0, j] = valor_marco       
        img_filtrada[alto-1, j] = valor_marco  
        
    return img_filtrada

@njit
def filtro_gaussiano_manual(img_gris):
    alto, ancho = img_gris.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(1, alto - 1):
        for j in range(1, ancho - 1):
            suma = (
                1 * int(img_gris[i-1, j-1]) + 2 * int(img_gris[i-1, j]) + 1 * int(img_gris[i-1, j+1]) +
                2 * int(img_gris[i,   j-1]) + 4 * int(img_gris[i,   j]) + 2 * int(img_gris[i,   j+1]) +
                1 * int(img_gris[i+1, j-1]) + 2 * int(img_gris[i+1, j]) + 1 * int(img_gris[i+1, j+1])
            )
            img_res[i, j] = suma // 16
            
    for i in range(alto):
        img_res[i, 0] = 0; img_res[i, ancho-1] = 0
    for j in range(ancho):
        img_res[0, j] = 0; img_res[alto-1, j] = 0
    return img_res

# MEJORAMIENTO Y RUIDO
@njit
def transformacion_logaritmica_manual(img_gris):
    alto, ancho = img_gris.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    c = 255.0 / math.log(256.0)
    for i in range(alto):
        for j in range(ancho):
            val = c * math.log(1.0 + img_gris[i, j])
            img_res[i, j] = int(val)
    return img_res

@njit
def transformacion_gamma_manual(img_gris, gamma):
    alto, ancho = img_gris.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            r_norm = img_gris[i, j] / 255.0
            val = (r_norm ** gamma) * 255.0
            if val > 255: val = 255
            if val < 0: val = 0
            img_res[i, j] = int(val)
    return img_res

@njit
def ecualizar_histograma_manual(img_gris):
    alto, ancho = img_gris.shape
    n_pixeles = alto * ancho
    hist = np.zeros(256, dtype=np.int32)
    for i in range(alto):
        for j in range(ancho):
            hist[img_gris[i, j]] += 1
            
    cdf = np.zeros(256, dtype=np.int32)
    mapa = np.zeros(256, dtype=np.uint8)
    cdf[0] = hist[0]
    mapa[0] = int((255.0 * cdf[0]) / n_pixeles) 
    for i in range(1, 256):
        cdf[i] = cdf[i-1] + hist[i]
        mapa[i] = int((255.0 * cdf[i]) / n_pixeles)
        
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            img_res[i, j] = mapa[img_gris[i, j]]
    return img_res

@njit
def agregar_ruido_sp_manual(img_gris, probabilidad):
    alto, ancho = img_gris.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            r = np.random.rand() 
            if r < (probabilidad / 2): img_res[i, j] = 0    
            elif r < probabilidad: img_res[i, j] = 255  
            else: img_res[i, j] = img_gris[i, j] 
    return img_res


# MORFOLOGÍA MATEMÁTICA (BÁSICA)
@njit
def dilatacion_manual(img_gris, iteraciones):
    alto, ancho = img_gris.shape
    img_res = img_gris.copy()
    for _ in range(iteraciones):
        temp = img_res.copy()
        for i in range(1, alto - 1):
            for j in range(1, ancho - 1):
                max_val = 0 
                for ki in range(-1, 2):
                    for kj in range(-1, 2):
                        if img_res[i+ki, j+kj] > max_val: 
                            max_val = img_res[i+ki, j+kj] 
                temp[i, j] = max_val 
        img_res = temp 
    return img_res

@njit
def erosion_manual(img_gris, iteraciones):
    alto, ancho = img_gris.shape
    img_res = img_gris.copy()
    for _ in range(iteraciones):
        temp = img_res.copy()
        for i in range(1, alto - 1):
            for j in range(1, ancho - 1):
                min_val = 255 
                for ki in range(-1, 2):
                    for kj in range(-1, 2):
                        if img_res[i+ki, j+kj] < min_val: 
                            min_val = img_res[i+ki, j+kj] 
                temp[i, j] = min_val 
        img_res = temp
    return img_res

@njit
def apertura_manual(img_gris, iteraciones):
    paso1 = erosion_manual(img_gris, iteraciones)
    paso2 = dilatacion_manual(paso1, iteraciones)
    return paso2

@njit
def cerradura_manual(img_gris, iteraciones):
    paso1 = dilatacion_manual(img_gris, iteraciones)
    paso2 = erosion_manual(paso1, iteraciones)
    return paso2


# MORFOLOGÍA AVANZADA (TEORÍA DE CONJUNTOS, ESQUELETIZACIÓN Y RECONSTRUCCIÓN)
@njit
def erosion_con_kernel_manual(img_gris, kernel):
    alto, ancho = img_gris.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(1, alto - 1):
        for j in range(1, ancho - 1):
            es_acierto = True
            for ki in range(3):
                for kj in range(3):
                    if kernel[ki, kj] == 1:
                        if img_gris[i + (ki - 1), j + (kj - 1)] < 128:
                            es_acierto = False
                            break
                if not es_acierto: break
            if es_acierto:
                img_res[i, j] = 255
    return img_res

@njit
def interseccion_manual(img_A, img_B):
    alto, ancho = img_A.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            if img_A[i, j] >= 128 and img_B[i, j] >= 128:
                img_res[i, j] = 255
    return img_res

@njit
def hit_or_miss_teorico_manual(img_gris, B_fg, B_bg):
    img1 = erosion_con_kernel_manual(img_gris, B_fg)
    ime_c = invertir_manual(img_gris)
    img2 = erosion_con_kernel_manual(ime_c, B_bg)
    imo = interseccion_manual(img1, img2)
    return imo

@njit
def esqueletizacion_manual(img_gris):
    """
    Thinning iterativo rotando el elemento estructurante 8 veces.
    Incluye la llave (ciclo While) solicitada.
    """
    alto, ancho = img_gris.shape
    img_res = img_gris.copy()

    # 8 Rotaciones del Molde para Foreground (B_fg)
    fg_list = np.array([
        [[0,0,0], [0,1,0], [1,1,1]], 
        [[0,0,0], [1,1,0], [0,1,0]], 
        [[1,0,0], [1,1,0], [1,0,0]], 
        [[0,1,0], [1,1,0], [0,0,0]], 
        [[1,1,1], [0,1,0], [0,0,0]], 
        [[0,1,0], [0,1,1], [0,0,0]], 
        [[0,0,1], [0,1,1], [0,0,1]], 
        [[0,0,0], [0,1,1], [0,1,0]]  
    ], dtype=np.uint8)

    # 8 Rotaciones del Molde para Background (B_bg)
    bg_list = np.array([
        [[1,1,1], [0,0,0], [0,0,0]], 
        [[0,1,1], [0,0,1], [0,0,0]], 
        [[0,0,1], [0,0,1], [0,0,1]], 
        [[0,0,0], [0,0,1], [0,1,1]], 
        [[0,0,0], [0,0,0], [1,1,1]], 
        [[0,0,0], [1,0,0], [1,1,0]], 
        [[1,0,0], [1,0,0], [1,0,0]], 
        [[1,1,0], [1,0,0], [0,0,0]]  
    ], dtype=np.uint8)

    blancos_prev = -1
    blancos_act = 0
    # Conteo inicial de blancos para la llave
    for i in range(alto):
        for j in range(ancho):
            if img_res[i, j] >= 128: 
                blancos_act += 1

    iters = 0
    # LLAVE: ciclo que se detiene cuando los blancos ya no cambian
    while blancos_prev != blancos_act and iters < 150:
        blancos_prev = blancos_act
        for k in range(8):
            hm = hit_or_miss_teorico_manual(img_res, fg_list[k], bg_list[k])
            for i in range(alto):
                for j in range(ancho):
                    if hm[i, j] == 255: 
                        img_res[i, j] = 0

        blancos_act = 0
        for i in range(alto):
            for j in range(ancho):
                if img_res[i, j] >= 128: 
                    blancos_act += 1
        iters += 1
        
    return img_res

@njit
def reconstruccion_morfologica_manual(marcador, mascara):
    """
    Dilatación Geodésica: Dilata la semilla (marcador) iterativamente pero 
    la interseca (AND) con el marco original (mascara) para que no se desborde.
    Se detiene cuando la imagen ya no cambia (Idempotencia).
    """
    alto, ancho = marcador.shape
    img_res = marcador.copy()
    
    while True:
        # 1. Dilatar la semilla 1 vez
        dilatado = dilatacion_manual(img_res, 1)
        
        # 2. Intersecar con la Máscara para "chocar con el marco"
        nuevo_marcador = interseccion_manual(dilatado, mascara)
        
        # 3. Revisar la llave: ¿Hubo algún cambio respecto a la iteración anterior?
        cambio = False
        for i in range(alto):
            for j in range(ancho):
                if img_res[i, j] != nuevo_marcador[i, j]:
                    cambio = True
                    break
            if cambio:
                break
                
        # Si ya no pudo crecer más (chocó totalmente con el marco), terminamos
        if not cambio:
            break
            
        # Si sí creció, actualizamos y damos otra vuelta
        for i in range(alto):
            for j in range(ancho):
                img_res[i, j] = nuevo_marcador[i, j]
                
    return img_res

# MATEMÁTICA DE MATRICES
@njit
def restar_matrices_manual(img_A, img_B):
    alto, ancho = img_A.shape
    img_res = np.zeros((alto, ancho), dtype=np.uint8)
    for i in range(alto):
        for j in range(ancho):
            val = int(img_A[i, j]) - int(img_B[i, j])
            if val < 0: val = 0 
            img_res[i, j] = np.uint8(val)
    return img_res

# INTERFAZ GRÁFICA (CustomTkinter)

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class VisionLabApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Laboratorio de Visión - M.S.C. Alexander")
        self.geometry("1400x950")

        self.img_actual = None
        self.img_orig_visor = None 
        self.historial_visor = [] 
        self.historial_estados_ram = [] 

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkScrollableFrame(self, width=380, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        # CONTROLES SUPERIORES
        ctk.CTkLabel(self.sidebar, text="VISIÓN ARTIFICIAL Alexander", font=ctk.CTkFont(size=22, weight="bold")).pack(pady=10)
        ctk.CTkButton(self.sidebar, text="Carga Imagen", command=self.cargar_imagen, fg_color="#34495e").pack(pady=5)
        ctk.CTkButton(self.sidebar, text="Convertir a Grises (YIQ)", command=self.accion_convertir_grises, fg_color="#2980b9", hover_color="#3498db").pack(pady=5)
        
        frame_estados = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_estados.pack(pady=10)
        ctk.CTkButton(frame_estados, text="Deshacer (Ctrl+Z)", command=self.deshacer, fg_color="#c0392b", hover_color="#e74c3c", width=140).pack(side="left", padx=5)
        ctk.CTkButton(frame_estados, text="Reset Total", command=self.reset_total, fg_color="#7f8c8d", hover_color="#95a5a6", width=140).pack(side="right", padx=5)

        self.bind('<Control-z>', lambda event: self.deshacer())
        self.lbl_mensaje = ctk.CTkLabel(self.sidebar, text="", text_color="#f1c40f", font=ctk.CTkFont(weight="bold"))
        self.lbl_mensaje.pack(pady=5)

        # GUI: BLOQUE 1
        self.crear_titulo_principal("BLOQUE 1")

        self.crear_titulo_seccion("Transformaciones Geométricas")
        frame_geo = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_geo.pack(pady=2)
        ctk.CTkButton(frame_geo, text="Invertir", command=lambda: self.aplicar_filtro_matematico(invertir_manual), width=90).pack(side="left", padx=2)
        ctk.CTkButton(frame_geo, text="Esp. Horiz", command=lambda: self.aplicar_filtro_matematico(trans_espejo_horizontal), width=90).pack(side="left", padx=2)
        ctk.CTkButton(frame_geo, text="Esp. Vert", command=lambda: self.aplicar_filtro_matematico(trans_espejo_vertical), width=90).pack(side="right", padx=2)

        self.crear_titulo_seccion("Binarización Interactiva")
        self.lbl_umbral = ctk.CTkLabel(self.sidebar, text="Umbral: 127", text_color="#3498db", font=ctk.CTkFont(weight="bold"))
        self.lbl_umbral.pack(pady=(2,0))
        self.slider_umbral = ctk.CTkSlider(self.sidebar, from_=0, to=255, command=self.evento_slider)
        self.slider_umbral.set(127)
        self.slider_umbral.pack(pady=5)
        ctk.CTkButton(self.sidebar, text="Calcular Otsu", command=self.aplicar_otsu, fg_color="#27ae60", hover_color="#2ecc71").pack(pady=5)
        self.lbl_conteo = ctk.CTkLabel(self.sidebar, text="Blancos: 0 | Negros: 0", font=ctk.CTkFont(size=12))
        self.lbl_conteo.pack(pady=2)

        self.crear_titulo_seccion("Filtros Espaciales")
        ctk.CTkButton(self.sidebar, text="Media (4 Vecinos)", command=lambda: self.aplicar_filtro_matematico(filtro_vecindad_manual, 0, 4)).pack(pady=2)
        ctk.CTkButton(self.sidebar, text="Media (8 Vecinos)", command=lambda: self.aplicar_filtro_matematico(filtro_vecindad_manual, 0, 8)).pack(pady=2)
        ctk.CTkButton(self.sidebar, text="Mediana (4 Vecinos)", command=lambda: self.aplicar_filtro_matematico(filtro_vecindad_manual, 1, 4)).pack(pady=2)
        ctk.CTkButton(self.sidebar, text="Mediana (8 Vecinos)", command=lambda: self.aplicar_filtro_matematico(filtro_vecindad_manual, 1, 8)).pack(pady=2)

        self.crear_titulo_seccion("Cuantización de Bits")
        frame_cuant1 = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_cuant1.pack(pady=2)
        ctk.CTkButton(frame_cuant1, text="8 Bits", command=lambda: self.aplicar_filtro_matematico(cuantizar_manual, 8), width=85).pack(side="left", padx=2)
        ctk.CTkButton(frame_cuant1, text="6 Bits", command=lambda: self.aplicar_filtro_matematico(cuantizar_manual, 6), width=85).pack(side="left", padx=2)
        ctk.CTkButton(frame_cuant1, text="4 Bits", command=lambda: self.aplicar_filtro_matematico(cuantizar_manual, 4), width=85).pack(side="right", padx=2)
        frame_cuant2 = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_cuant2.pack(pady=2)
        ctk.CTkButton(frame_cuant2, text="2 Bits", command=lambda: self.aplicar_filtro_matematico(cuantizar_manual, 2), width=130).pack(side="left", padx=2)
        ctk.CTkButton(frame_cuant2, text="1 Bit", command=lambda: self.aplicar_filtro_matematico(cuantizar_manual, 1), width=130).pack(side="right", padx=2)

        # GUI: BLOQUE 2
        ctk.CTkLabel(self.sidebar, text="").pack(pady=5)
        self.crear_titulo_principal("BLOQUE 2")

        self.crear_titulo_seccion("Mejoramiento y Contraste")
        ctk.CTkButton(self.sidebar, text="Logaritmo (Aclarar Oscuros)", command=lambda: self.aplicar_filtro_matematico(transformacion_logaritmica_manual)).pack(pady=2)
        frame_gamma = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_gamma.pack(pady=2)
        ctk.CTkButton(frame_gamma, text="Gamma < 1", command=lambda: self.aplicar_filtro_matematico(transformacion_gamma_manual, 0.4), width=140).pack(side="left", padx=2)
        ctk.CTkButton(frame_gamma, text="Gamma > 1", command=lambda: self.aplicar_filtro_matematico(transformacion_gamma_manual, 2.5), width=140).pack(side="right", padx=2)
        ctk.CTkButton(self.sidebar, text="Ecualizar Histograma (CDF)", command=lambda: self.aplicar_filtro_matematico(ecualizar_histograma_manual), fg_color="#d35400", hover_color="#e67e22").pack(pady=5)

        self.crear_titulo_seccion("Generación de Ruido")
        ctk.CTkButton(self.sidebar, text="Agregar Ruido (Sal y Pimienta)", command=lambda: self.aplicar_filtro_matematico(agregar_ruido_sp_manual, 0.05), fg_color="#8e44ad", hover_color="#9b59b6").pack(pady=2)

        self.crear_titulo_seccion("Filtro con Marcos (Padding)")
        ctk.CTkButton(self.sidebar, text="Filtro Gaussiano G(X,Y)", command=lambda: self.aplicar_filtro_matematico(filtro_gaussiano_manual)).pack(pady=2)
        
        # GUI: BLOQUE 3
        ctk.CTkLabel(self.sidebar, text="").pack(pady=5)
        self.crear_titulo_principal("BLOQUE 3")

        self.crear_titulo_seccion("Filtros Morfológicos (3x3)")
        
        frame_morfo1 = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_morfo1.pack(pady=2)
        self.entry_dil = ctk.CTkEntry(frame_morfo1, width=35, placeholder_text="1")
        self.entry_dil.insert(0, "1") 
        self.entry_dil.pack(side="left", padx=5)
        ctk.CTkButton(frame_morfo1, text="Dilatación (Máx)", command=self.accion_dilatacion, width=130, fg_color="#16a085").pack(side="left", padx=2)
        
        frame_morfo2 = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_morfo2.pack(pady=2)
        self.entry_ero = ctk.CTkEntry(frame_morfo2, width=35, placeholder_text="1")
        self.entry_ero.insert(0, "1") 
        self.entry_ero.pack(side="left", padx=5)
        ctk.CTkButton(frame_morfo2, text="Erosión (Mín)", command=self.accion_erosion, width=130, fg_color="#f39c12").pack(side="left", padx=2)

        frame_morfo3 = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_morfo3.pack(pady=2)
        ctk.CTkButton(frame_morfo3, text="Apertura", command=self.accion_apertura, width=130, fg_color="#2c3e50").pack(side="left", padx=5)
        ctk.CTkButton(frame_morfo3, text="Cerradura", command=self.accion_cerradura, width=130, fg_color="#2c3e50").pack(side="left", padx=5)

        self.crear_titulo_seccion("Operación Aritmética Dinámica (A - B)")
        frame_ops_a = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_ops_a.pack(pady=2)
        ctk.CTkLabel(frame_ops_a, text="Matriz A:").pack(side="left", padx=2)
        self.combo_img_a = ctk.CTkComboBox(frame_ops_a, values=["ULTIMA ACTUALIZACION", "ESTADO A-1", "ESTADO A-2", "ESTADO A-3", "ESTADO A-4", "ORIGINAL (FIJA)"], width=180)
        self.combo_img_a.pack(side="left", padx=5)
        self.combo_img_a.set("ULTIMA ACTUALIZACION")

        frame_ops_b = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_ops_b.pack(pady=2)
        ctk.CTkLabel(frame_ops_b, text="Matriz B:").pack(side="left", padx=2)
        self.combo_img_b = ctk.CTkComboBox(frame_ops_b, values=["ULTIMA ACTUALIZACION", "ESTADO A-1", "ESTADO A-2", "ESTADO A-3", "ESTADO A-4", "ORIGINAL (FIJA)"], width=180)
        self.combo_img_b.pack(side="left", padx=5)
        self.combo_img_b.set("ORIGINAL (FIJA)")
        ctk.CTkButton(self.sidebar, text="Restar (A - B) -> Extraer Gradiente", command=self.accion_restar_historial, fg_color="#8e44ad", hover_color="#9b59b6").pack(pady=5)

        # GUI: BLOQUE 4
        ctk.CTkLabel(self.sidebar, text="").pack(pady=5)
        self.crear_titulo_principal("BLOQUE 4")

        self.crear_titulo_seccion("Detección Hit-or-Miss (Teoría de Conjuntos)")
        frame_hm = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        frame_hm.pack(pady=2)
        self.combo_hit_miss = ctk.CTkComboBox(frame_hm, values=["Esq. Sup Derecha", "Esq. Sup Izquierda", "Esq. Inf Derecha", "Esq. Inf Izquierda"], width=180)
        self.combo_hit_miss.pack(side="left", padx=5)
        self.combo_hit_miss.set("Esq. Sup Derecha")
        ctk.CTkButton(self.sidebar, text="Aplicar Img1 ∩ Img2", command=self.accion_hit_or_miss_teorico, fg_color="#e74c3c", hover_color="#c0392b").pack(pady=5)
        
        self.crear_titulo_seccion("Algoritmos Avanzados")
        ctk.CTkButton(self.sidebar, text="Esqueletización (Thinning iterativo)", command=self.accion_esqueletizacion, fg_color="#1abc9c", hover_color="#16a085").pack(pady=5)
        ctk.CTkButton(self.sidebar, text="Apertura por Reconstrucción", command=self.accion_reconstruccion, fg_color="#34495e", hover_color="#2c3e50").pack(pady=5)

        # PANEL CENTRAL DE VISORES
        self.main_content = ctk.CTkFrame(self, fg_color="#1e1e1e")
        self.main_content.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        for i in range(3): self.main_content.grid_columnconfigure(i, weight=1)
        for i in range(2): self.main_content.grid_rowconfigure(i, weight=1)

        self.lbl_titulos = []
        self.lbl_canvases = []
        textos_titulos = ["1. ORIGINAL (FIJA)", "2. ESTADO A-4", "3. ESTADO A-3", "4. ESTADO A-2", "5. ESTADO A-1", "6. ULTIMA ACTUALIZACION"]
        
        contador = 0
        for r in range(2): 
            for c in range(3): 
                frame_panel = ctk.CTkFrame(self.main_content, fg_color="transparent")
                frame_panel.grid(row=r, column=c, padx=10, pady=10, sticky="nsew")
                color_titulo = "#2ecc71" if contador == 0 else "#e67e22" if contador < 5 else "#3498db"
                lbl_tit = ctk.CTkLabel(frame_panel, text=textos_titulos[contador], font=ctk.CTkFont(size=14, weight="bold"), text_color=color_titulo)
                lbl_tit.pack(pady=(5, 0))
                self.lbl_titulos.append(lbl_tit)
                lbl_img = ctk.CTkLabel(frame_panel, text="En espera de iniciar")
                lbl_img.pack(expand=True, fill="both")
                self.lbl_canvases.append(lbl_img)
                contador += 1

    # CONTROLADORES DE LA INTERFAZ

    def accion_dilatacion(self):
        try: iters = int(self.entry_dil.get())
        except ValueError: iters = 1
        self.aplicar_filtro_matematico(dilatacion_manual, iters)

    def accion_erosion(self):
        try: iters = int(self.entry_ero.get())
        except ValueError: iters = 1
        self.aplicar_filtro_matematico(erosion_manual, iters)

    def accion_apertura(self):
        try: iters = int(self.entry_ero.get())
        except ValueError: iters = 1
        self.aplicar_filtro_matematico(apertura_manual, iters)

    def accion_cerradura(self):
        try: iters = int(self.entry_dil.get())
        except ValueError: iters = 1
        self.aplicar_filtro_matematico(cerradura_manual, iters)
        
    def accion_hit_or_miss_teorico(self):
        opcion = self.combo_hit_miss.get()
        if opcion == "Esq. Sup Derecha":
            B_fg = np.array([[0,0,0], [1,1,0], [0,1,0]], dtype=np.uint8)
            B_bg = np.array([[0,1,1], [0,0,1], [0,0,0]], dtype=np.uint8)
        elif opcion == "Esq. Sup Izquierda":
            B_fg = np.array([[0,0,0], [0,1,1], [0,1,0]], dtype=np.uint8)
            B_bg = np.array([[1,1,0], [1,0,0], [0,0,0]], dtype=np.uint8)
        elif opcion == "Esq. Inf Derecha":
            B_fg = np.array([[0,1,0], [1,1,0], [0,0,0]], dtype=np.uint8)
            B_bg = np.array([[0,0,0], [0,0,1], [0,1,1]], dtype=np.uint8)
        elif opcion == "Esq. Inf Izquierda":
            B_fg = np.array([[0,1,0], [0,1,1], [0,0,0]], dtype=np.uint8)
            B_bg = np.array([[0,0,0], [1,0,0], [1,1,0]], dtype=np.uint8)
        self.aplicar_filtro_matematico(hit_or_miss_teorico_manual, B_fg, B_bg)

    def accion_esqueletizacion(self):
        self.aplicar_filtro_matematico(esqueletizacion_manual)

    def accion_reconstruccion(self):
        if self.img_actual is not None:
            if not self.es_escala_grises():
                self.mostrar_alerta("HEY, TE FALTA CONVERTIR A GRIS")
                return
            
            try: iters = int(self.entry_ero.get())
            except ValueError: iters = 1
                
            self.guardar_estado_ram()
            
            # La MÁSCARA es el marco original
            mascara = self.img_actual.copy()
            
            # El MARCADOR (semilla) se obtiene erosionando N veces
            marcador = erosion_manual(mascara, iters)
            
            # Aplicamos la Dilatación Geodésica hasta reconstruir
            self.img_actual = reconstruccion_morfologica_manual(marcador, mascara)
            
            self.confirmar_cambio_y_actualizar_historial_visor()
        
    def obtener_matriz_por_nombre(self, nombre):
        if nombre == "ORIGINAL (FIJA)": return self.img_orig_visor
        if nombre == "ESTADO A-4": return self.historial_visor[0]
        if nombre == "ESTADO A-3": return self.historial_visor[1]
        if nombre == "ESTADO A-2": return self.historial_visor[2]
        if nombre == "ESTADO A-1": return self.historial_visor[3]
        if nombre == "ULTIMA ACTUALIZACION": return self.historial_visor[4]
        return self.img_actual

    def accion_restar_historial(self):
        if self.img_actual is None: return
        if not self.es_escala_grises():
            self.mostrar_alerta("HEY, TE FALTA CONVERTIR A GRIS")
            return
        nombre_a = self.combo_img_a.get()
        nombre_b = self.combo_img_b.get()
        matriz_a = self.obtener_matriz_por_nombre(nombre_a)
        matriz_b = self.obtener_matriz_por_nombre(nombre_b)
        
        if len(matriz_a.shape) == 3: matriz_a = convertir_grises_manual(matriz_a)
        if len(matriz_b.shape) == 3: matriz_b = convertir_grises_manual(matriz_b)
        
        img_gradiente = restar_matrices_manual(matriz_a, matriz_b)
        self.mostrar_gradiente_ventana_nueva(img_gradiente)
    
    def mostrar_gradiente_ventana_nueva(self, matriz_gradiente):
        ventana_gradiente = ctk.CTkToplevel(self)
        ventana_gradiente.title("ESTADO DE GRADIENTE")
        ventana_gradiente.geometry("600x650")
        ctk.CTkLabel(ventana_gradiente, text="ESTADO DE GRADIENTE", font=ctk.CTkFont(size=18, weight="bold"), text_color="#8e44ad").pack(pady=10)
        lbl_img_gradiente = ctk.CTkLabel(ventana_gradiente, text="")
        lbl_img_gradiente.pack(expand=True, fill="both", padx=10, pady=10)
        
        if len(matriz_gradiente.shape) == 3: img_rgb = cv2.cvtColor(matriz_gradiente, cv2.COLOR_BGR2RGB)
        else: img_rgb = cv2.cvtColor(matriz_gradiente, cv2.COLOR_GRAY2RGB)
        
        img_pil = Image.fromarray(img_rgb)
        ancho_max = 550; alto_max = 550
        if img_pil.width > ancho_max or img_pil.height > alto_max:
            img_pil.thumbnail((ancho_max, alto_max))
        img_tk = ImageTk.PhotoImage(img_pil)
        lbl_img_gradiente.configure(image=img_tk, text="")
        lbl_img_gradiente.image = img_tk 
        ventana_gradiente.focus()

    def crear_titulo_principal(self, texto):
        ctk.CTkLabel(self.sidebar, text=texto, font=ctk.CTkFont(size=16, weight="bold"), text_color="#2ecc71").pack(pady=(15, 5))

    def crear_titulo_seccion(self, texto):
        ctk.CTkLabel(self.sidebar, text=texto, font=ctk.CTkFont(size=13, weight="bold"), text_color="#ecf0f1").pack(pady=(10, 2))

    def mostrar_alerta(self, texto):
        self.lbl_mensaje.configure(text=texto)
        self.after(3000, lambda: self.lbl_mensaje.configure(text=""))

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(filetypes=[("Imagenes", "*.jpg *.png *.jpeg *.bmp")])
        if ruta:
            img = cv2.imread(ruta)
            alto, ancho = img.shape[:2]
            ancho_max_visor = 400
            if ancho > ancho_max_visor:
                escala = ancho_max_visor / ancho
                img = cv2.resize(img, (int(ancho * escala), int(alto * escala)))
            self.img_original_color = img.copy()
            self.img_actual = self.img_original_color.copy()
            self.img_orig_visor = self.img_original_color.copy() 
            self.historial_estados_ram.clear()
            self.historial_visor = [self.img_orig_visor.copy() for _ in range(5)]
            self.actualizar_visor()

    def guardar_estado_ram(self):
        if self.img_actual is not None:
            self.historial_estados_ram.append(self.img_actual.copy())
            if len(self.historial_estados_ram) > 15: self.historial_estados_ram.pop(0)

    def deshacer(self):
        if len(self.historial_estados_ram) > 0:
            self.img_actual = self.historial_estados_ram.pop()
            self.historial_visor.pop() 
            self.historial_visor.insert(0, self.img_orig_visor.copy())
            self.actualizar_visor()

    def reset_total(self):
        if hasattr(self, 'img_original_color'):
            self.guardar_estado_ram()
            self.img_actual = self.img_original_color.copy()
            self.historial_visor = [self.img_orig_visor.copy() for _ in range(5)]
            self.actualizar_visor()

    def accion_convertir_grises(self):
        if self.img_actual is not None:
            if len(self.img_actual.shape) == 3: 
                self.guardar_estado_ram()
                self.img_actual = convertir_grises_manual(self.img_actual)
                self.confirmar_cambio_y_actualizar_historial_visor()
            else: self.mostrar_alerta("La imagen ya está en grises.")

    def es_escala_grises(self):
        return len(self.img_actual.shape) == 2

    def aplicar_filtro_matematico(self, funcion_numba, *args):
        if self.img_actual is not None:
            if not self.es_escala_grises():
                self.mostrar_alerta("HEY, TE FALTA CONVERTIR A GRIS")
                return
            self.guardar_estado_ram()
            self.img_actual = funcion_numba(self.img_actual, *args)
            self.confirmar_cambio_y_actualizar_historial_visor()

    def evento_slider(self, valor):
        if self.img_actual is not None:
            if not self.es_escala_grises():
                self.mostrar_alerta("HEY, TE FALTA CONVERTIR A GRIS")
                return
            umbral = int(valor)
            self.lbl_umbral.configure(text=f"Umbral: {umbral}")
            img_bin, blancos, negros = binarizar_y_contar_manual(self.img_actual, umbral)
            self.lbl_conteo.configure(text=f"Blancos: {blancos:,} | Negros: {negros:,}")
            self.actualizar_visor_grilla(img_actual_for_viewer=img_bin)

    def aplicar_otsu(self):
        if self.img_actual is not None:
            if not self.es_escala_grises():
                self.mostrar_alerta("HEY, TE FALTA CONVERTIR A GRIS")
                return
            self.guardar_estado_ram()
            umbral_otsu, _ = cv2.threshold(self.img_actual, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            umbral_otsu = int(umbral_otsu)
            self.slider_umbral.set(umbral_otsu)
            self.lbl_umbral.configure(text=f"Umbral Otsu: {umbral_otsu}")
            self.img_actual, blancos, negros = binarizar_y_contar_manual(self.img_actual, umbral_otsu)
            self.lbl_conteo.configure(text=f"Blancos: {blancos:,} | Negros: {negros:,}")
            self.confirmar_cambio_y_actualizar_historial_visor()

    def confirmar_cambio_y_actualizar_historial_visor(self):
        self.historial_visor.pop(0) 
        self.historial_visor.append(self.img_actual.copy()) 
        self.actualizar_visor()

    def actualizar_visor(self):
        self.actualizar_visor_grilla(img_actual_for_viewer=None)

    def actualizar_visor_grilla(self, img_actual_for_viewer=None):
        self.renderizar_matriz_en_canvas_especifico(self.img_orig_visor, self.lbl_canvases[0])
        for i in range(4): 
            self.renderizar_matriz_en_canvas_especifico(self.historial_visor[i], self.lbl_canvases[i+1])
        if img_actual_for_viewer is not None:
            self.renderizar_matriz_en_canvas_especifico(img_actual_for_viewer, self.lbl_canvases[5])
        else:
            self.renderizar_matriz_en_canvas_especifico(self.historial_visor[4], self.lbl_canvases[5])

    def renderizar_matriz_en_canvas_especifico(self, matriz, canvas_label):
        if matriz is not None:
            if len(matriz.shape) == 3: img_rgb = cv2.cvtColor(matriz, cv2.COLOR_BGR2RGB)
            else: img_rgb = cv2.cvtColor(matriz, cv2.COLOR_GRAY2RGB)
            
            img_pil = Image.fromarray(img_rgb)
            ancho_max_final = 380; alto_max_final = 400
            if img_pil.width > ancho_max_final or img_pil.height > alto_max_final:
                img_pil.thumbnail((ancho_max_final, alto_max_final))
            
            img_tk = ImageTk.PhotoImage(img_pil)
            canvas_label.configure(image=img_tk, text="")
            canvas_label.image = img_tk 

# MAIN
if __name__ == "__main__":
    app = VisionLabApp()
    app.mainloop()