import os
import cv2
import numpy as np
import glob
import time
import threading
import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext

class ExtractorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Módulo 1: Extractor y Orquestador de Datasets")
        self.root.geometry("750x700")
        
        self.ruta_origen = tk.StringVar()
        self.ruta_destino = tk.StringVar()
        self.proyecto = tk.StringVar(value="DSA")
        self.modo = tk.StringVar(value="PREPROCESADO")
        
        self.MAPEO_UNIFICADO = {0: "Coral_Vivo", 1: "Coral_Blanqueado", 2: "Sustrato"}
        self.PREFIJOS = {"Coral_Vivo": "CV", "Coral_Blanqueado": "CB", "Sustrato": "SU"}
        self.contadores = {"Coral_Vivo": 1, "Coral_Blanqueado": 1, "Sustrato": 1}
        
        self._construir_interfaz()

    def _construir_interfaz(self):
        frame_config = tk.LabelFrame(self.root, text="1. Configuración de Rutas", padx=10, pady=10)
        frame_config.pack(fill=tk.X, padx=10, pady=5)
        tk.Button(frame_config, text="Seleccionar Dataset Origen (YOLO)", command=self._seleccionar_origen, width=30).grid(row=0, column=0, pady=5)
        tk.Entry(frame_config, textvariable=self.ruta_origen, width=60, state='readonly').grid(row=0, column=1, padx=5)
        tk.Button(frame_config, text="Seleccionar Carpeta Destino Maestro", command=self._seleccionar_destino, width=30).grid(row=1, column=0, pady=5)
        tk.Entry(frame_config, textvariable=self.ruta_destino, width=60, state='readonly').grid(row=1, column=1, padx=5)

        frame_params = tk.LabelFrame(self.root, text="2. Parámetros de Procesamiento", padx=10, pady=10)
        frame_params.pack(fill=tk.X, padx=10, pady=5)
        tk.Label(frame_params, text="Dataset (Prefijo):").grid(row=0, column=0, padx=5)
        ttk.Combobox(frame_params, textvariable=self.proyecto, values=["DSA", "DSB"], state="readonly", width=15).grid(row=0, column=1, padx=5)
        tk.Label(frame_params, text="Modo Óptico:").grid(row=0, column=2, padx=5)
        ttk.Combobox(frame_params, textvariable=self.modo, values=["CRUDO", "PREPROCESADO"], state="readonly", width=15).grid(row=0, column=3, padx=5)

        self.btn_iniciar = tk.Button(self.root, text="INICIAR EXTRACCIÓN", command=self.iniciar_proceso, bg="#27ae60", fg="white", font=("Arial", 11, "bold"), pady=10)
        self.btn_iniciar.pack(fill=tk.X, padx=10, pady=10)
        
        # PANEL DE TELEMETRÍA EN INTERFAZ
        self.lbl_tiempo = tk.Label(self.root, text="Tiempo de Ejecución: 0.00s | Estado: Esperando", font=("Arial", 12, "bold"), fg="#27ae60")
        self.lbl_tiempo.pack(pady=5)

        self.consola = scrolledtext.ScrolledText(self.root, bg="black", fg="#00ff00", font=("Consolas", 10), state=tk.DISABLED)
        self.consola.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def log(self, mensaje):
        self.root.after(0, self._escribir_log, mensaje)

    def _escribir_log(self, mensaje):
        self.consola.config(state=tk.NORMAL)
        self.consola.insert(tk.END, mensaje + "\n")
        self.consola.see(tk.END)
        self.consola.config(state=tk.DISABLED)

    def _seleccionar_origen(self):
        ruta = filedialog.askdirectory(title="Selecciona el Dataset en formato YOLO")
        if ruta: self.ruta_origen.set(ruta)

    def _seleccionar_destino(self):
        ruta = filedialog.askdirectory(title="Selecciona la carpeta maestra de salida")
        if ruta: self.ruta_destino.set(ruta)

    def preprocesar(self, img_bgr):
        img_filtrada = cv2.medianBlur(img_bgr, 3)
        gris = cv2.cvtColor(img_filtrada, cv2.COLOR_BGR2GRAY)
        media = cv2.mean(gris)[0]
        gamma = np.log(media / 255.0) / np.log(0.5) if media > 0 else 1.0
        gamma = max(0.1, min(gamma, 5.0))
        tabla = np.array([((i / 255.0) ** (1.0/gamma)) * 255 for i in np.arange(0, 256)]).astype("uint8")
        img_gamma = cv2.LUT(img_filtrada, tabla)
        lab = cv2.cvtColor(img_gamma, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=max(1.0, min(100.0 / (cv2.meanStdDev(l)[1][0][0] + 10), 6.0)), tileGridSize=(8, 8))
        lab_eq = cv2.merge((clahe.apply(l), a, b))
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    def iniciar_proceso(self):
        if not self.ruta_origen.get() or not self.ruta_destino.get():
            self.log("[ERROR] Selecciona rutas.")
            return
        self.btn_iniciar.config(state=tk.DISABLED)
        self.lbl_tiempo.config(text="Estado: Procesando...", fg="#f39c12")
        threading.Thread(target=self._ejecutar_extraccion, daemon=True).start()

    def _ejecutar_extraccion(self):
        inicio_tiempo = time.time()
        origen = self.ruta_origen.get()
        dir_salida = os.path.join(self.ruta_destino.get(), f"{self.proyecto.get()}_{self.modo.get()}")
        
        for _, clase in self.MAPEO_UNIFICADO.items():
            os.makedirs(os.path.join(dir_salida, clase), exist_ok=True)
            
        parches_totales = 0
        for split in ["train", "valid", "test"]:
            dir_imagenes = os.path.join(origen, split, "images")
            dir_etiquetas = os.path.join(origen, split, "labels")
            if not os.path.exists(dir_imagenes): continue

            for img_path in glob.glob(os.path.join(dir_imagenes, '*.*')):
                nombre_sin_ext = os.path.splitext(os.path.basename(img_path))[0]
                txt_path = os.path.join(dir_etiquetas, nombre_sin_ext + ".txt")
                if not os.path.exists(txt_path): continue
                
                img = cv2.imread(img_path)
                if img is None: continue
                
                # ORDEN CORRECTO: 1ero Preprocesamiento Global (si aplica)
                if self.modo.get() == "PREPROCESADO":
                    img = self.preprocesar(img)
                
                alto_img, ancho_img = img.shape[:2]
                with open(txt_path, 'r') as f: lineas = f.readlines()

                for linea in lineas:
                    datos = linea.strip().split()
                    if len(datos) != 5: continue
                    id_clase = int(datos[0])
                    if id_clase not in self.MAPEO_UNIFICADO: continue

                    nombre_clase = self.MAPEO_UNIFICADO[id_clase]
                    x_centro, y_centro, w_norm, h_norm = map(float, datos[1:])
                    w_pixel, h_pixel = int(w_norm * ancho_img), int(h_norm * alto_img)
                    x_min = max(0, int((x_centro * ancho_img) - (w_pixel / 2)))
                    y_min = max(0, int((y_centro * alto_img) - (h_pixel / 2)))
                    x_max = min(ancho_img, x_min + w_pixel)
                    y_max = min(alto_img, y_min + h_pixel)

                    if x_max <= x_min or y_max <= y_min: continue

                    # 2do Extraer parche de la imagen ya preprocesada
                    recorte = img[y_min:y_max, x_min:x_max]
                    tensor_224 = cv2.resize(recorte, (224, 224), interpolation=cv2.INTER_CUBIC)

                    prefijo = self.PREFIJOS[nombre_clase]
                    num_consecutivo = self.contadores[nombre_clase]
                    nombre_archivo = f"{prefijo}_{num_consecutivo:05d}.jpg"
                    cv2.imwrite(os.path.join(dir_salida, nombre_clase, nombre_archivo), tensor_224)
                    
                    self.contadores[nombre_clase] += 1
                    parches_totales += 1

        tiempo_total = time.time() - inicio_tiempo
        self.root.after(0, lambda: self.lbl_tiempo.config(text=f"Tiempo de Ejecución: {tiempo_total:.2f} s | Parches: {parches_totales}", fg="#27ae60"))
        self.log(f"\n[+] PROCESO FINALIZADO.")
        self.root.after(0, lambda: self.btn_iniciar.config(state=tk.NORMAL))

if __name__ == "__main__":
    root = tk.Tk()
    app = ExtractorGUI(root)
    root.mainloop()