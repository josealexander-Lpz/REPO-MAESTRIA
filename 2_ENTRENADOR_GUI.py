import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm
import copy
import threading
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext
from sklearn.metrics import precision_recall_fscore_support

class EntrenadorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Módulo 2: Motor de Entrenamiento")
        self.root.geometry("850x750")
        
        self.ruta_dataset = tk.StringVar()
        self.nombre_modelo = tk.StringVar(value="mobilenetv4_optimo.pth")
        self.epochs = tk.IntVar(value=5)
        self.batch_size = tk.IntVar(value=32)
        
        # CORRECCIÓN 1: LR más bajo para Transfer Learning
        self.learning_rate = tk.DoubleVar(value=0.0001) 
        
        self._construir_interfaz()

    def _construir_interfaz(self):
        frame_rutas = tk.LabelFrame(self.root, text="1. Dataset y Salida", padx=10, pady=10)
        frame_rutas.pack(fill=tk.X, padx=10, pady=5)
        tk.Button(frame_rutas, text="Cargar Dataset Estructurado", command=self._seleccionar_dataset, width=25).grid(row=0, column=0, pady=5)
        tk.Entry(frame_rutas, textvariable=self.ruta_dataset, width=60, state='readonly').grid(row=0, column=1, padx=5)
        tk.Label(frame_rutas, text="Nombre Modelo (.pth):").grid(row=1, column=0, sticky="e", pady=5)
        tk.Entry(frame_rutas, textvariable=self.nombre_modelo, width=60).grid(row=1, column=1, padx=5)

        frame_hyper = tk.LabelFrame(self.root, text="2. Hiperparámetros Clínicos", padx=10, pady=10)
        frame_hyper.pack(fill=tk.X, padx=10, pady=5)
        tk.Label(frame_hyper, text="Épocas:").grid(row=0, column=0, padx=5)
        tk.Spinbox(frame_hyper, from_=1, to=100, textvariable=self.epochs, width=8).grid(row=0, column=1, padx=5)
        tk.Label(frame_hyper, text="Batch Size:").grid(row=0, column=2, padx=5)
        ttk.Combobox(frame_hyper, textvariable=self.batch_size, values=[8, 16, 32, 64], state="readonly", width=8).grid(row=0, column=3, padx=5)
        tk.Label(frame_hyper, text="Learning Rate:").grid(row=0, column=4, padx=5)
        tk.Entry(frame_hyper, textvariable=self.learning_rate, width=10).grid(row=0, column=5, padx=5)

        self.btn_entrenar = tk.Button(self.root, text="INICIAR ENTRENAMIENTO", command=self.iniciar_entrenamiento, bg="#c0392b", fg="white", font=("Arial", 11, "bold"), pady=10)
        self.btn_entrenar.pack(fill=tk.X, padx=10, pady=10)
        
        self.lbl_tiempo = tk.Label(self.root, text="Tiempo Total: 0.00s | Mejor F1-Score: 0.00%", font=("Arial", 12, "bold"), fg="#c0392b")
        self.lbl_tiempo.pack(pady=5)

        self.consola = scrolledtext.ScrolledText(self.root, bg="#1e272e", fg="#00d2d3", font=("Consolas", 10), state=tk.DISABLED)
        self.consola.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def log(self, mensaje):
        self.root.after(0, self._escribir_log, mensaje)

    def _escribir_log(self, mensaje):
        self.consola.config(state=tk.NORMAL)
        self.consola.insert(tk.END, mensaje + "\n")
        self.consola.see(tk.END)
        self.consola.config(state=tk.DISABLED)

    def _seleccionar_dataset(self):
        ruta = filedialog.askdirectory(title="Selecciona la carpeta del Dataset procesado")
        if ruta: self.ruta_dataset.set(ruta)

    def iniciar_entrenamiento(self):
        if not self.ruta_dataset.get(): return
        self.btn_entrenar.config(state=tk.DISABLED)
        self.lbl_tiempo.config(text="Entrenando (Aplicando Regularización)...", fg="#f39c12")
        threading.Thread(target=self._rutina_entrenamiento, daemon=True).start()

    def _rutina_entrenamiento(self):
        inicio_total = time.time()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.log(f"[*] Hardware activo: {device}")
        
        # CORRECCIÓN 2: Aumento de datos severo SOLO en entrenamiento para evitar memorización
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Validación limpia (Solo lo que vería la cámara en la vida real)
        transform_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        dataset_t = datasets.ImageFolder(root=self.ruta_dataset.get(), transform=transform_train)
        dataset_v = datasets.ImageFolder(root=self.ruta_dataset.get(), transform=transform_val)
        self.log(f"[*] Clases identificadas: {dataset_t.classes}")
        
        # Partición matemática exacta
        indices = np.random.permutation(len(dataset_t))
        train_size = int(0.8 * len(dataset_t))
        train_idx, val_idx = indices[:train_size], indices[train_size:]
        
        train_sub = Subset(dataset_t, train_idx)
        val_sub = Subset(dataset_v, val_idx)

        train_loader = DataLoader(train_sub, batch_size=self.batch_size.get(), shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_sub, batch_size=self.batch_size.get(), shuffle=False, pin_memory=True)

        # CORRECCIÓN 3: Agregar Dropout (drop_rate=0.3) para apagar el 30% de las neuronas aleatoriamente
        self.log("[*] Instanciando MobileNetV4 con Dropout (0.3)...")
        model = timm.create_model('mobilenetv4_conv_small', pretrained=True, num_classes=3, drop_rate=0.3)
        model = model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        
        # CORRECCIÓN 4: Weight Decay más fuerte en AdamW para castigar pesos inflados
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate.get(), weight_decay=1e-2)

        mejor_f1 = 0.0
        ruta_guardado = os.path.join(os.path.dirname(self.ruta_dataset.get()), self.nombre_modelo.get())

        for epoch in range(self.epochs.get()):
            inicio_epoca = time.time()
            
            # --- FASE DE ENTRENAMIENTO ---
            model.train()
            running_loss = 0.0
            corrects_train = 0
            
            for imagenes, etiquetas in train_loader:
                imagenes, etiquetas = imagenes.to(device), etiquetas.to(device)
                optimizer.zero_grad()
                outputs = model(imagenes)
                loss = criterion(outputs, etiquetas)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * imagenes.size(0)
                _, preds = torch.max(outputs, 1)
                corrects_train += torch.sum(preds == etiquetas.data)

            train_loss = running_loss / len(train_sub)
            train_acc = corrects_train.double() / len(train_sub)
            
            # --- FASE DE VALIDACIÓN Y TELEMETRÍA ---
            model.eval()
            val_loss = 0.0
            y_true = []
            y_pred = []
            
            with torch.no_grad():
                for imagenes, etiquetas in val_loader:
                    imagenes, etiquetas = imagenes.to(device), etiquetas.to(device)
                    outputs = model(imagenes)
                    loss = criterion(outputs, etiquetas)
                    val_loss += loss.item() * imagenes.size(0)
                    
                    _, preds = torch.max(outputs, 1)
                    y_true.extend(etiquetas.cpu().numpy())
                    y_pred.extend(preds.cpu().numpy())
            
            val_loss = val_loss / len(val_sub)
            
            # CORRECCIÓN 5: Cálculo Clínico de Parámetros
            precision, recall, f1_score, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
            
            fin_epoca = time.time()
            
            # Reporte en Consola
            self.log(f"\n--- Época {epoch+1}/{self.epochs.get()} ({fin_epoca - inicio_epoca:.1f}s) ---")
            self.log(f"ENTRENAMIENTO -> Loss: {train_loss:.4f} | Exactitud: {train_acc*100:.2f}%")
            self.log(f"VALIDACIÓN    -> Loss: {val_loss:.4f}   | F1-Score:  {f1_score*100:.2f}%")
            self.log(f"MÉTRICAS EXTRA-> Precisión: {precision*100:.2f}% | Recall: {recall*100:.2f}%")
            
            # Guardado basado en F1-Score (la métrica más estricta), no en Exactitud inflada.
            if f1_score > mejor_f1:
                mejor_f1 = f1_score
                torch.save(model.state_dict(), ruta_guardado)
                self.log(f" [+] ¡Checkpoint Guardado! Mejor F1-Score alcanzado.")
                
            tiempo_actual = time.time() - inicio_total
            self.root.after(0, lambda t=tiempo_actual, f=mejor_f1: self.lbl_tiempo.config(text=f"Tiempo: {t/60:.1f} min | Mejor F1-Score: {f*100:.2f}%", fg="#c0392b"))

        self.root.after(0, lambda: self.btn_entrenar.config(state=tk.NORMAL))
        self.log("\n[+] ENTRENAMIENTO CLÍNICO FINALIZADO.")

if __name__ == "__main__":
    root = tk.Tk()
    app = EntrenadorGUI(root)
    root.mainloop()