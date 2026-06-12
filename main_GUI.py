import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO
from collections import Counter
import os

model = YOLO('yolov10x.pt')

original_pil = None
full_original_pil = None
full_processed_pil = None
current_image_path = None
top_img_label = None
bottom_img_label = None
listbox_detections = None
listbox_counts = None
status_label = None

last_browse_folder = os.path.dirname(os.path.abspath(__file__))
last_export_folder = os.path.dirname(os.path.abspath(__file__))

def get_contrast_color(bgr_color):
    luminance = 0.299 * bgr_color[2] + 0.587 * bgr_color[1] + 0.114 * bgr_color[0]
    return (0, 0, 0) if luminance > 127 else (255, 255, 255)

def draw_numbered_boxes(pil_img, results):
    img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    boxes = results.boxes.xyxy.cpu().numpy()
    cls_ids = results.boxes.cls.cpu().numpy().astype(int)
    confidences = results.boxes.conf.cpu().numpy()
    colors = []

    for i in range(80):
        hue = (i * 45) % 180
        hsv_color = np.uint8([[[hue, 255, 255]]])
        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
        colors.append(tuple(map(int, bgr_color)))

    for idx, (box, cls_id, conf) in enumerate(zip(boxes, cls_ids, confidences), 1):
        x1, y1, x2, y2 = map(int, box)
        color = colors[cls_id % len(colors)]
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), color, 2)
        label = model.names[cls_id]
        text = f"{idx}: {label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tx, ty = x1, y1 - 5 if y1 - 5 > th else y1 + th + 5
        text_color = get_contrast_color(color)
        cv2.rectangle(img_cv, (tx, ty - th - 4), (tx + tw + 4, ty), color, -1)
        cv2.putText(img_cv, text, (tx + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)

    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

def show_thumbnail(label, pil_img, max_size=(460, 260)):
    display = pil_img.copy()
    display.thumbnail(max_size, Image.Resampling.LANCZOS)
    imgtk = ImageTk.PhotoImage(display)
    label.config(image=imgtk)
    label.image = imgtk

def open_zoom_window(img_pil, title):
    win = tk.Toplevel()
    win.title(title)
    win.geometry("900x700")
    frame = tk.Frame(win)
    frame.pack(fill=tk.BOTH, expand=True)
    canvas = tk.Canvas(frame)
    hbar = tk.Scrollbar(frame, orient=tk.HORIZONTAL, command=canvas.xview)
    vbar = tk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
    canvas.configure(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
    canvas.grid(row=0, column=0, sticky="nsew")
    hbar.grid(row=1, column=0, sticky="ew")
    vbar.grid(row=0, column=1, sticky="ns")
    frame.grid_rowconfigure(0, weight=1)
    frame.grid_columnconfigure(0, weight=1)
    original = img_pil
    zoom = 1.0
    photo = None
    image_item = None

    def update_display():
        nonlocal photo, image_item
        w, h = original.size
        new_w = int(w * zoom)
        new_h = int(h * zoom)
        scaled = original.resize((new_w, new_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(scaled)

        if image_item:
            canvas.itemconfig(image_item, image=photo)
            canvas.config(scrollregion=canvas.bbox(tk.ALL))
        else:
            image_item = canvas.create_image(0, 0, anchor=tk.NW, image=photo)
            canvas.config(scrollregion=canvas.bbox(tk.ALL))

    def on_mousewheel(event):
        nonlocal zoom
        if event.delta:
            zoom *= 1.1 if event.delta > 0 else 0.9
        elif event.num == 4:
            zoom *= 1.1
        elif event.num == 5:
            zoom *= 0.9
        zoom = max(0.2, min(5.0, zoom))
        update_display()

    canvas.bind("<MouseWheel>", on_mousewheel)
    update_display()

def browse_and_process():
    global original_pil, full_original_pil, full_processed_pil, current_image_path, last_browse_folder
    path = filedialog.askopenfilename(initialdir=last_browse_folder, filetypes=[("Images", "*.png *.jpg *.jpeg")])

    if not path:
        return
    current_image_path = path
    last_browse_folder = os.path.dirname(path)
    full_original_pil = Image.open(path).convert("RGB")
    original_pil = full_original_pil.copy()
    show_thumbnail(top_img_label, original_pil)
    status_label.config(text="Detecting...")
    root.update()
    results = model(current_image_path)[0]

    if results.boxes is not None:
        full_processed_pil = draw_numbered_boxes(full_original_pil, results)
        show_thumbnail(bottom_img_label, full_processed_pil)
        listbox_detections.delete(0, tk.END)
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)
        confidences = results.boxes.conf.cpu().numpy()

        class_names = []
        for idx, (cid, conf) in enumerate(zip(cls_ids, confidences), 1):
            name = model.names[cid]
            class_names.append(name)
            listbox_detections.insert(tk.END, f"#{idx}  {name}  ({conf:.2f})")
        counter = Counter(class_names)

        listbox_counts.delete(0, tk.END)
        for obj, cnt in counter.items():
            listbox_counts.insert(tk.END, f"{obj}: {cnt}")
        status_label.config(text=f"Found {len(results.boxes)} objects")

    else:
        full_processed_pil = full_original_pil.copy()
        show_thumbnail(bottom_img_label, full_original_pil)
        listbox_detections.delete(0, tk.END)
        listbox_counts.delete(0, tk.END)
        status_label.config(text="No objects")

def export_results():
    global last_export_folder

    if full_processed_pil is None:
        status_label.config(text="No processed image to export.", fg="red")
        return
    
    folder = filedialog.askdirectory(title="Select folder to save results", initialdir=last_export_folder)
    if not folder:
        return
    
    last_export_folder = folder
    base = os.path.splitext(os.path.basename(current_image_path))[0]
    img_path = os.path.join(folder, f"{base}_detected.jpg")
    full_processed_pil.save(img_path, "JPEG", quality=95)
    txt_path = os.path.join(folder, f"{base}_detections.txt")

    with open(txt_path, "w") as f:
        f.write("DETECTIONS:\n")
        f.write("\n".join(listbox_detections.get(0, tk.END)))
        f.write("\n\nCLASS COUNTS:\n")
        f.write("\n".join(listbox_counts.get(0, tk.END)))
    status_label.config(text=f"Exported to {folder}")

def on_original_click(event):
    if full_original_pil:
        open_zoom_window(full_original_pil, "Original Image (Zoomable)")

def on_processed_click(event):
    if full_processed_pil:
        open_zoom_window(full_processed_pil, "Processed Image (Zoomable)")

root = tk.Tk()
root.title("YOLOv10x Detector")
root.geometry("900x700")
root.resizable(False, False)

root.grid_rowconfigure(0, weight=1)
root.grid_columnconfigure(0, weight=1)

main_frame = tk.Frame(root)
main_frame.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
main_frame.grid_rowconfigure(0, weight=1)
main_frame.grid_columnconfigure(0, weight=1)

left_frame = tk.Frame(main_frame, bg="white")
left_frame.grid(row=0, column=0, sticky="nsew")

left_frame.grid_rowconfigure(0, weight=0)
left_frame.grid_rowconfigure(1, weight=0)
left_frame.grid_rowconfigure(2, weight=0)
left_frame.grid_rowconfigure(3, weight=0)
left_frame.grid_rowconfigure(4, weight=1)
left_frame.grid_columnconfigure(0, weight=1)

tk.Label(left_frame, text="by Mohammad Amin Hassanpour", font=("Arial", 8, "italic"),
         fg="gray").grid(row=0, column=0, sticky="w", pady=(0,5))

tk.Label(left_frame, text="Original Image (click to zoom)", font=("Arial", 10, "bold")).grid(row=1, column=0, pady=(0,5))
top_img_label = tk.Label(left_frame, bg="lightgray", width=480, height=270)
top_img_label.grid(row=2, column=0, pady=(0,15))
top_img_label.bind("<Button-1>", on_original_click)

tk.Label(left_frame, text="Processed Image (click to zoom)", font=("Arial", 10, "bold")).grid(row=3, column=0, pady=(0,5))
bottom_img_label = tk.Label(left_frame, bg="lightgray", width=480, height=270)
bottom_img_label.grid(row=4, column=0, sticky="n")
bottom_img_label.bind("<Button-1>", on_processed_click)

right_frame = tk.Frame(main_frame, width=280)
right_frame.grid(row=0, column=1, sticky="ns", padx=(10,0))
right_frame.grid_propagate(False)

tk.Button(right_frame, text="Browse Image", command=browse_and_process, width=22).pack(pady=(0,5))
tk.Button(right_frame, text="Export Results", command=export_results, width=22).pack(pady=(0,10))

tk.Label(right_frame, text="Detections (with Confidence)", font=("Arial", 9, "bold")).pack(anchor="w")
listbox_detections = tk.Listbox(right_frame, height=12, font=("Consolas", 8))
listbox_detections.pack(fill=tk.BOTH, expand=True, pady=(2,5))

tk.Label(right_frame, text="Class Counts", font=("Arial", 9, "bold")).pack(anchor="w")
listbox_counts = tk.Listbox(right_frame, height=8, font=("Consolas", 8))
listbox_counts.pack(fill=tk.BOTH, expand=True, pady=(2,0))

status_label = tk.Label(root, text="Ready",fg="red", bd=1, relief=tk.SUNKEN, anchor=tk.W)
status_label.grid(row=1, column=0, sticky="ew")

root.mainloop()