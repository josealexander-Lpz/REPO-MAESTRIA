import cv2
import numpy as np
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk


# FOURIER PARAMETRIZADO CON EXTRACCIÓN DE 1D

def procesar_fourier_parametrizado(img_gris, r_interno, r_externo, tipo_filtro, usar_gauss):
    # Transformada y Centrado
    f = np.fft.fft2(img_gris)
    fshift = np.fft.fftshift(f) 
    
    # Magnitud Original (Para visualizar)
    magnitud_original = 20 * np.log(np.abs(fshift) + 1)
    img_espectro = cv2.normalize(magnitud_original, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Creación de la Máscara
    alto, ancho = fshift.shape
    centro_y, centro_x = alto // 2, ancho // 2
    mascara = np.zeros((alto, ancho), dtype=np.float32)
    
    Y, X = np.ogrid[:alto, :ancho]
    dist_sq = (X - centro_x)**2 + (Y - centro_y)**2
    dist = np.sqrt(dist_sq)
    
    # LÓGICA DE FILTROS PARAMETRIZADA
    if not usar_gauss:
        # Filtros Ideales (Corte Abrupto)
        if tipo_filtro == "Pasa Baja": mascara[dist <= r_externo] = 1
        elif tipo_filtro == "Pasa Alta": mascara[dist > r_interno] = 1
        elif tipo_filtro == "Pasa Banda": mascara[(dist >= r_interno) & (dist <= r_externo)] = 1
    else:
        # Filtros Gaussianos (Transición Suave)
        r_ext = max(1, r_externo)
        r_int = max(1, r_interno)
        campana_ext = np.exp(-dist_sq / (2 * (r_ext**2)))
        campana_int = np.exp(-dist_sq / (2 * (r_int**2)))
        
        if tipo_filtro == "Pasa Baja": mascara = campana_ext
        elif tipo_filtro == "Pasa Alta": mascara = 1 - campana_int
        elif tipo_filtro == "Pasa Banda":
            mascara = campana_ext - campana_int
            mascara = np.clip(mascara, 0, 1)

    # Multiplicación en Dominio de Frecuencia
    fshift_filtrado = fshift * mascara
    
    # Magnitud Filtrada (Para la máscara visual)
    magnitud_filtrada = 20 * np.log(np.abs(fshift_filtrado) + 1)
    img_mascara = cv2.normalize(magnitud_filtrada, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Transformada Inversa
    f_ishift = np.fft.ifftshift(fshift_filtrado) 
    img_back = np.fft.ifft2(f_ishift)            
    img_back = np.abs(img_back)                  
    img_resultado = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # EXTRACCIÓN DE DATOS PARA LA GRÁFICA 1D Y EL PIZARRÓN
    # Tomamos la fila central del espectro para ver el "Perfil" de las ondas
    perfil_orig = magnitud_original[centro_y, :]
    perfil_filt = magnitud_filtrada[centro_y, :]
    componente_dc = fshift[centro_y, centro_x] # El valor central (Brillo promedio)
    
    return img_espectro, img_mascara, img_resultado, perfil_orig, perfil_filt, componente_dc


# GENERADOR DEL OSCILOSCOPIO (GRÁFICA 1D)

def dibujar_grafica_1d(perfil_orig, perfil_filt, ancho=900, alto=180):
    """Crea una gráfica de líneas mostrando cómo se cortan las frecuencias"""
    lienzo = np.zeros((alto, ancho, 3), dtype=np.uint8)
    lienzo[:] = (25, 25, 25) # Fondo oscuro
    
    # Escalar los arrays al ancho de la ventana
    longitud = len(perfil_orig)
    x_coords = np.linspace(0, ancho - 1, longitud, dtype=np.int32)
    
    # Normalizar valores a la altura de la gráfica
    max_val = max(np.max(perfil_orig), 1)
    
    pts_orig = np.column_stack((x_coords, alto - (perfil_orig / max_val * (alto - 20)).astype(np.int32)))
    pts_filt = np.column_stack((x_coords, alto - (perfil_filt / max_val * (alto - 20)).astype(np.int32)))
    
    # Dibujar las líneas
    cv2.polylines(lienzo, [pts_orig], isClosed=False, color=(100, 100, 100), thickness=2) # Gris (Original)
    cv2.polylines(lienzo, [pts_filt], isClosed=False, color=(0, 255, 0), thickness=2)     # Verde (Filtrado)
    
    # Dibujar Eje Central (Frecuencia 0 / Componente DC)
    centro_x = ancho // 2
    cv2.line(lienzo, (centro_x, 0), (centro_x, alto), (0, 0, 255), 1)
    cv2.putText(lienzo, "Freq 0 (Brillo Base)", (centro_x + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(lienzo, "- Frecuencias Altas (Bordes)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(lienzo, "+ Frecuencias Altas (Bordes)", (ancho - 220, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Leyenda
    cv2.putText(lienzo, "Gris: Energia de Ondas Original | Verde: Energia de Ondas Tras el Filtro", (10, alto - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return lienzo


# INTERFAZ GRÁFICA 

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class FourierDidacticoApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Analizador de Frecuencias Fourier - M.S.C. Alexander")
        self.geometry("1400x950")
        
        self.img_espacial = None
        self.img_resultado_actual = None # Variable para guardar el resultado de la fusión

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)


        # PANEL LATERAL DE CONTROLES
       
        self.sidebar = ctk.CTkFrame(self, width=320, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        ctk.CTkLabel(self.sidebar, text="Analizador de Frecuencias", font=ctk.CTkFont(size=20, weight="bold"), text_color="#3498db").pack(pady=(15, 10))
        
        ctk.CTkButton(self.sidebar, text="Cargar Nueva Imagen", command=self.cargar_imagen, fg_color="#2c3e50").pack(pady=5)
        
        ctk.CTkLabel(self.sidebar, text="--- TIPO DE FILTRO ---", text_color="#7f8c8d").pack(pady=(10, 5))
        self.tipo_filtro_var = ctk.StringVar(value="Pasa Baja")
        ctk.CTkRadioButton(self.sidebar, text="Pasa Baja (Borra texturas)", variable=self.tipo_filtro_var, value="Pasa Baja", command=self.actualizar).pack(pady=2)
        ctk.CTkRadioButton(self.sidebar, text="Pasa Alta (Borra el fondo)", variable=self.tipo_filtro_var, value="Pasa Alta", command=self.actualizar).pack(pady=2)
        ctk.CTkRadioButton(self.sidebar, text="Pasa Banda (Extraer Rango)", variable=self.tipo_filtro_var, value="Pasa Banda", command=self.actualizar).pack(pady=2)

        self.switch_gauss = ctk.CTkSwitch(self.sidebar, text="Ecuación Gaussiana\n(Transición Suave)", command=self.actualizar)
        self.switch_gauss.pack(pady=10)

        ctk.CTkLabel(self.sidebar, text="--- PARÁMETROS DE CORTE ---", text_color="#7f8c8d").pack(pady=(5, 5))
        
        self.lbl_radio_int = ctk.CTkLabel(self.sidebar, text="Radio Interno: 10", font=ctk.CTkFont(weight="bold"))
        self.lbl_radio_int.pack()
        self.slider_int = ctk.CTkSlider(self.sidebar, from_=1, to=200, command=self.actualizar)
        self.slider_int.set(10)
        self.slider_int.pack(pady=(0, 5))

        self.lbl_radio_ext = ctk.CTkLabel(self.sidebar, text="Radio Externo: 40", font=ctk.CTkFont(weight="bold"))
        self.lbl_radio_ext.pack()
        self.slider_ext = ctk.CTkSlider(self.sidebar, from_=2, to=200, command=self.actualizar)
        self.slider_ext.set(40)
        self.slider_ext.pack(pady=(0, 10))

        # BOTÓN DE FUSIÓN
        ctk.CTkButton(self.sidebar, text="Fusionar Resultado (Aplicar como Base)", command=self.fusionar_filtro, fg_color="#f39c12", hover_color="#d35400").pack(pady=5)

        # PIZARRÓN MATEMÁTICO EN VIVO
        ctk.CTkLabel(self.sidebar, text="--- CÁLCULO EN VIVO ---", text_color="#7f8c8d").pack(pady=(5, 5))
        self.pizarron = ctk.CTkTextbox(self.sidebar, height=180, width=300, font=ctk.CTkFont(family="Consolas", size=12), text_color="#2ecc71")
        self.pizarron.pack(pady=5)
        self.actualizar_pizarron("Esperando imagen...")

      
        # PANEL CENTRAL
   
        self.main_content = ctk.CTkFrame(self, fg_color="#1e1e1e")
        self.main_content.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        
        self.main_content.grid_columnconfigure(0, weight=1)
        self.main_content.grid_columnconfigure(1, weight=1)
        self.main_content.grid_rowconfigure(0, weight=3) 
        self.main_content.grid_rowconfigure(1, weight=3) 
        self.main_content.grid_rowconfigure(2, weight=2) 

        self.lbl_canvases = []
        
        titulos = [
            "1. Dominio Espacial (Imagen Original)\nSignificado: Matriz de píxeles (Coordenadas X, Y).\nFunción: Muestra la intensidad de luz real capturada por la cámara.",
            
            "2. Transformada Discreta de Fourier (Espectro)\nSignificado: Convierte la imagen a Ondas y Frecuencias.\nFunción: Mide qué tan rápido cambian los colores (Bordes vs Fondos).",
            
            "3. Dominio de Frecuencia (Máscara de Filtro)\nSignificado: Matriz de Multiplicación (0s y 1s o Ecuación Gaussiana).\nFunción: Bloquea o deja pasar ondas específicas para limpiar la imagen.",
            
            "4. Transformada Inversa de Fourier (Resultado)\nSignificado: Reconstrucción desde el Dominio de Frecuencia al Espacial.\nFunción: Convierte las ondas matemáticas filtradas de vuelta a píxeles."
        ]
        
        for i, titulo in enumerate(titulos):
            row, col = divmod(i, 2)
            frame_panel = ctk.CTkFrame(self.main_content, fg_color="transparent")
            frame_panel.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            
            ctk.CTkLabel(frame_panel, text=titulo, font=ctk.CTkFont(size=12, weight="bold"), text_color="#ecf0f1", justify="center").pack(pady=2)
            
            lbl_img = ctk.CTkLabel(frame_panel, text="Esperando procesamiento...")
            lbl_img.pack(expand=True, fill="both")
            self.lbl_canvases.append(lbl_img)
            
        frame_grafica = ctk.CTkFrame(self.main_content, fg_color="transparent")
        frame_grafica.grid(row=2, column=0, columnspan=2, padx=5, pady=5, sticky="nsew")
        ctk.CTkLabel(frame_grafica, text="Osciloscopio: Perfil de Frecuencias Transversal (Corte Horizontal del Espectro)", font=ctk.CTkFont(size=14, weight="bold"), text_color="#f1c40f").pack()
        self.lbl_grafica = ctk.CTkLabel(frame_grafica, text="Esperando gráfica...")
        self.lbl_grafica.pack(expand=True, fill="both")

    def actualizar_pizarron(self, texto):
        self.pizarron.configure(state="normal")
        self.pizarron.delete("1.0", "end")
        self.pizarron.insert("1.0", texto)
        self.pizarron.configure(state="disabled")

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(filetypes=[("Imagenes", "*.jpg *.png *.jpeg *.bmp")])
        if ruta:
            img_color = cv2.imread(ruta)
            img_gris = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
            
            alto, ancho = img_gris.shape
            if ancho > 400 or alto > 400:
                escala = min(400/ancho, 400/alto)
                self.img_espacial = cv2.resize(img_gris, (int(ancho*escala), int(alto*escala)))
            else:
                self.img_espacial = img_gris.copy()
            
            self.img_resultado_actual = None
            max_radio = min(self.img_espacial.shape[0], self.img_espacial.shape[1]) // 2
            self.slider_int.configure(to=max_radio)
            self.slider_ext.configure(to=max_radio)
            self.actualizar()

    def fusionar_filtro(self):
        """Toma el resultado actual y lo convierte en la nueva imagen base para aplicar más filtros"""
        if self.img_resultado_actual is not None:
            self.img_espacial = self.img_resultado_actual.copy()
            self.actualizar()
            self.actualizar_pizarron("¡FILTRO FUSIONADO EXITOSAMENTE!\nLa imagen base ha sido actualizada.\nPuedes aplicar un nuevo filtro sobre el resultado anterior.")

    def actualizar(self, valor=None):
        if getattr(self, 'img_espacial', None) is None: return
        
        r_int = int(self.slider_int.get())
        r_ext = int(self.slider_ext.get())
        tipo = self.tipo_filtro_var.get()
        usar_gauss = self.switch_gauss.get() == 1

        if tipo == "Pasa Banda" and r_int >= r_ext:
            r_int = r_ext - 1
            self.slider_int.set(r_int)

        self.lbl_radio_int.configure(text=f"Radio Interno: {r_int}")
        self.lbl_radio_ext.configure(text=f"Radio Externo: {r_ext}")
        
        self.slider_int.configure(state="normal" if tipo in ["Pasa Alta", "Pasa Banda"] else "disabled")
        self.slider_ext.configure(state="normal" if tipo in ["Pasa Baja", "Pasa Banda"] else "disabled")

        # EJECUTAR MATEMÁTICA
        img_esp, img_masc, img_res, perf_orig, perf_filt, dc = procesar_fourier_parametrizado(
            self.img_espacial, r_int, r_ext, tipo, usar_gauss
        )
        
        # Guardamos el resultado en memoria por si decide fusionar
        self.img_resultado_actual = img_res
        
        # ACTUALIZAR LOS 4 CUADROS
        self.mostrar_matriz(self.img_espacial, 0, (330, 330))
        self.mostrar_matriz(img_esp, 1, (330, 330))
        self.mostrar_matriz(img_masc, 2, (330, 330))
        self.mostrar_matriz(img_res, 3, (330, 330))
        
        # ACTUALIZAR GRÁFICA 1D
        img_grafica = dibujar_grafica_1d(perf_orig, perf_filt)
        img_pil = Image.fromarray(img_grafica)
        img_tk = ImageTk.PhotoImage(img_pil)
        self.lbl_grafica.configure(image=img_tk, text="")
        self.lbl_grafica.image = img_tk

        # ACTUALIZAR PIZARRÓN MATEMÁTICO
        txt_gauss = "Campana Gaussiana (Suavizado)" if usar_gauss else "Corte Ideal Abrupto (0 y 1)"
        matematicas = (
            f"--- TRANSFORMADA DE FOURIER ---\n"
            f"Brillo Promedio (Pico Central 0,0):\n"
            f"Real: {dc.real:.2e}\n"
            f"Imag: {dc.imag:.2e}i\n\n"
            f"--- APLICACION DE FILTRO ---\n"
            f"Ecuacion Usada: {txt_gauss}\n"
            f"Proceso: Frecuencias * Ecuacion\n\n"
            f"Analisis del Osciloscopio:\n"
            f"La linea gris es la energia pura.\n"
            f"La verde es lo que sobrevive al\n"
            f"filtro antes de regresar a pixeles."
        )
        self.actualizar_pizarron(matematicas)

    def mostrar_matriz(self, matriz, index_canvas, tamano):
        img_rgb = cv2.cvtColor(matriz, cv2.COLOR_GRAY2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil.thumbnail(tamano)
        img_tk = ImageTk.PhotoImage(img_pil)
        self.lbl_canvases[index_canvas].configure(image=img_tk, text="")
        self.lbl_canvases[index_canvas].image = img_tk

if __name__ == "__main__":
    app = FourierDidacticoApp()
    app.mainloop()