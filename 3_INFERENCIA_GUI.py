import os
import cv2
import time
import numpy as np
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image, ImageTk
import timm
import tkinter as tk
from tkinter import filedialog, scrolledtext
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import threading

def preprocesar(img_bgr):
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

class InferenciaMANGLEX:
    def __init__(self, root):
        self.root = root
        self.root.title("Motor de Inferencia Autónoma")
        self.root.geometry("1100x850") # Ventana más grande para alojar la consola
        
        self.ruta_modelo = None
        self.ruta_imagen = None
        self.modelo = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.transformaciones = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.MAPEO_CLASES = {0: "Coral_Vivo", 1: "Coral_Blanqueado", 2: "Sustrato"}
        self.COLORES_CLASES = {0: (0, 255, 0), 1: (0, 165, 255), 2: (128, 128, 128)}
        self.TAMANO_TENSOR = 224
        
        self._construir_interfaz()

    def _construir_interfaz(self):
        # 1. BOTONES SUPERIORES
        marco_controles = tk.Frame(self.root, bg="#2c3e50", pady=15)
        marco_controles.pack(fill=tk.X)
        
        tk.Button(marco_controles, text="1. Cargar Modelo (.pth)", command=self.cargar_modelo, font=("Arial", 10, "bold")).grid(row=0, column=0, padx=5)
        tk.Button(marco_controles, text="2. Imagen Individual", command=self.cargar_imagen, font=("Arial", 10, "bold")).grid(row=0, column=1, padx=5)
        
        self.var_optica = tk.BooleanVar(value=True)
        tk.Checkbutton(marco_controles, text="Activar Preprocesamiento", variable=self.var_optica, bg="#2c3e50", fg="white", selectcolor="#34495e").grid(row=0, column=2, padx=5)
        
        self.btn_inferir = tk.Button(marco_controles, text="3. INFERIR IMAGEN", command=self.ejecutar_inferencia_individual, bg="#27ae60", fg="white", font=("Arial", 10, "bold"), state=tk.DISABLED)
        self.btn_inferir.grid(row=0, column=3, padx=10)

        self.btn_masivo = tk.Button(marco_controles, text="EVALUACIÓN MASIVA (Test)", command=self.iniciar_evaluacion_masiva, bg="#8e44ad", fg="white", font=("Arial", 10, "bold"), state=tk.DISABLED)
        self.btn_masivo.grid(row=0, column=4, padx=10)
        
        self.lbl_estado = tk.Label(self.root, text="Estado: Esperando carga de modelo...", font=("Arial", 12, "bold"), fg="#2980b9", pady=5)
        self.lbl_estado.pack()

        # 2. CANVAS PARA LA IMAGEN VISUAL
        self.canvas = tk.Canvas(self.root, bg="black", height=450)
        self.canvas.pack(fill=tk.BOTH, expand=False, padx=20, pady=5)
        
        # 3. CONSOLA VIRTUAL INTEGRADA (NUEVO)
        frame_consola = tk.LabelFrame(self.root, text="Panel de Telemetría y Resultados", font=("Arial", 11, "bold"), fg="#333333")
        frame_consola.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        self.consola = scrolledtext.ScrolledText(frame_consola, bg="#0d1117", fg="#00ff00", font=("Consolas", 11), state=tk.DISABLED)
        self.consola.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.log("[*] Interfaz inicializada. Esperando instrucciones...")

    def log(self, mensaje):
        self.root.after(0, self._escribir_log, mensaje)

    def _escribir_log(self, mensaje):
        self.consola.config(state=tk.NORMAL)
        self.consola.insert(tk.END, mensaje + "\n")
        self.consola.see(tk.END)
        self.consola.config(state=tk.DISABLED)

    def cargar_modelo(self):
        ruta = filedialog.askopenfilename(filetypes=[("PyTorch Models", "*.pth")])
        if ruta:
            self.ruta_modelo = ruta
            self.lbl_estado.config(text="Cargando modelo en GPU/CPU...")
            self.log(f"\n[*] Cargando arquitectura MobileNetV4 desde: {os.path.basename(ruta)}")
            self.root.update()
            
            t0 = time.time()
            self.modelo = timm.create_model('mobilenetv4_conv_small', pretrained=False, num_classes=3)
            self.modelo.load_state_dict(torch.load(self.ruta_modelo, map_location=self.device))
            self.modelo.to(self.device)
            self.modelo.eval()
            
            self.lbl_estado.config(text=f"Modelo Listo ({time.time()-t0:.2f}s)")
            self.log("[+] Modelo instanciado correctamente y listo para inferir.")
            self.btn_masivo.config(state=tk.NORMAL)
            if self.ruta_imagen: self.btn_inferir.config(state=tk.NORMAL)

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if ruta:
            self.ruta_imagen = ruta
            self.log(f"[*] Imagen seleccionada: {os.path.basename(ruta)}")
            img = Image.open(ruta)
            img.thumbnail((800, 450))
            self.img_tk = ImageTk.PhotoImage(img)
            self.canvas.create_image(500, 225, image=self.img_tk, anchor=tk.CENTER)
            if self.ruta_modelo: self.btn_inferir.config(state=tk.NORMAL)

    def ejecutar_inferencia_individual(self):
        inicio_total = time.time()
        self.lbl_estado.config(text="Procesando tensores...")
        self.log(f"\n[{time.strftime('%H:%M:%S')}] INICIANDO FLUJO DE INFERENCIA...")
        self.root.update()
        
        img_original = cv2.imread(self.ruta_imagen)
        
        if self.var_optica.get():
            self.log(" -> Aplicando Acondicionamiento Óptico (Filtro Mediana, Gamma, CLAHE)...")
            img_original = preprocesar(img_original)
            
        alto_orig, ancho_orig = img_original.shape[:2]
        nuevo_ancho = max(self.TAMANO_TENSOR, (ancho_orig // self.TAMANO_TENSOR) * self.TAMANO_TENSOR)
        nuevo_alto = max(self.TAMANO_TENSOR, (alto_orig // self.TAMANO_TENSOR) * self.TAMANO_TENSOR)
        
        self.log(f" -> Truncamiento geométrico a: {nuevo_ancho}x{nuevo_alto} píxeles.")
        img_ajustada = cv2.resize(img_original, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_CUBIC)
        
        img_visual = img_ajustada.copy()
        conteo_clases = {0: 0, 1: 0, 2: 0}
        total_parches = 0
        
        self.log(" -> Segmentando en parches e inyectando a la red neuronal...")
        for y in range(0, nuevo_alto, self.TAMANO_TENSOR):
            for x in range(0, nuevo_ancho, self.TAMANO_TENSOR):
                parche = img_ajustada[y:y+self.TAMANO_TENSOR, x:x+self.TAMANO_TENSOR]
                if parche.shape[0] != self.TAMANO_TENSOR or parche.shape[1] != self.TAMANO_TENSOR: continue
                
                tensor = self.transformaciones(cv2.cvtColor(parche, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    _, id_clase = torch.max(self.modelo(tensor), 1)
                    id_clase = id_clase.item()
                
                conteo_clases[id_clase] += 1
                total_parches += 1
                color = self.COLORES_CLASES[id_clase]
                cv2.rectangle(img_visual, (x, y), (x+self.TAMANO_TENSOR, y+self.TAMANO_TENSOR), color, 2)
                cv2.putText(img_visual, self.MAPEO_CLASES[id_clase], (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        tiempo_ms = (time.time() - inicio_total) * 1000
        
        img_vis_rgb = cv2.cvtColor(img_visual, cv2.COLOR_BGR2RGB)
        img_final = Image.fromarray(img_vis_rgb)
        img_final.thumbnail((800, 450))
        self.img_tk = ImageTk.PhotoImage(img_final)
        self.canvas.create_image(500, 225, image=self.img_tk, anchor=tk.CENTER)
        
        self.lbl_estado.config(text="Inferencia completada con éxito.")
        
        # IMPRESIÓN DIRECTA EN LA CONSOLA DE LA GUI
        self.log("\n" + "="*50)
        self.log("   REPORTE DE TELEMETRÍA Y COBERTURA BENTÓNICA")
        self.log("="*50)
        self.log(f"[*] Tiempo de Procesamiento Completo: {tiempo_ms:.2f} ms")
        self.log(f"[*] Total de parches matemáticos analizados: {total_parches}")
        self.log("--- DISTRIBUCIÓN DEL ECOSISTEMA ---")
        for id_clase, cantidad in conteo_clases.items():
            if total_parches > 0:
                porcentaje = (cantidad / total_parches) * 100
                self.log(f" -> {self.MAPEO_CLASES[id_clase].ljust(18)}: {porcentaje:05.2f}% ({cantidad} cuadrantes)")
        self.log("="*50 + "\n")

    def iniciar_evaluacion_masiva(self):
        ruta_test = filedialog.askdirectory(title="Selecciona la carpeta TEST del dataset maestro")
        if not ruta_test: return
        self.lbl_estado.config(text="Evaluando dataset completo...")
        threading.Thread(target=self._rutina_masiva, args=(ruta_test,), daemon=True).start()

    def _rutina_masiva(self, ruta_test):
        inicio_total = time.time()
        self.log(f"\n[{time.strftime('%H:%M:%S')}] INICIANDO EVALUACIÓN CLÍNICA MASIVA...")
        self.log(f" -> Directorio objetivo: {ruta_test}")
        
        dataset_test = datasets.ImageFolder(root=ruta_test, transform=self.transformaciones)
        test_loader = DataLoader(dataset_test, batch_size=32, shuffle=False)
        
        y_true = []
        y_pred = []
        
        with torch.no_grad():
            for imagenes, etiquetas in test_loader:
                imagenes = imagenes.to(self.device)
                outputs = self.modelo(imagenes)
                _, preds = torch.max(outputs, 1)
                y_true.extend(etiquetas.numpy())
                y_pred.extend(preds.cpu().numpy())
                
        tiempo_s = time.time() - inicio_total
        self.log(f"[+] Evaluación completada en: {tiempo_s:.2f} segundos.")
        self.log(" -> Desplegando Matriz de Confusión en ventana gráfica...")
        
        # Generar Reporte Textual en la GUI
        reporte = classification_report(y_true, y_pred, target_names=dataset_test.classes, zero_division=0)
        self.log("\n" + "="*50)
        self.log("   REPORTE ESTADÍSTICO DE RENDIMIENTO (TEST DATASET)")
        self.log("="*50)
        self.log("\n" + reporte)
        self.log("="*50 + "\n")
        
        self.root.after(0, lambda: self.lbl_estado.config(text="Evaluación masiva completada."))
        self.root.after(0, lambda: self._mostrar_matriz(y_true, y_pred, dataset_test.classes))

    def _mostrar_matriz(self, y_true, y_pred, clases):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=clases, yticklabels=clases)
        plt.title('Matriz de Confusión - MobileNetV4')
        plt.ylabel('Etiqueta Real')
        plt.xlabel('Predicción de la Red')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = InferenciaMANGLEX(root)
    root.mainloop()