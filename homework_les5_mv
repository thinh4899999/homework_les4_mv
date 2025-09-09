import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import os


class CircleDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🍊 Orange Detection - Phát hiện quả cam")
        self.root.geometry("1200x800")

        #Kích thước chuẩn để tham số phuf hợp với quả cam
        self.STANDARD_WIDTH = 800
        self.STANDARD_HEIGHT = 600

        self.image_path = None
        self.original_img = None
        self.processed_img = None
        self.resize_scale = 1.0  #Lưu tỷ lệ resize để hiển thị kết quả chính xác
        self.setup_ui()

    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)

        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Điều khiển", padding="10")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N), padx=(0, 10))

        # File selection
        ttk.Button(control_frame, text="Chọn ảnh", command=self.select_image).pack(pady=5, fill=tk.X)

        self.file_label = ttk.Label(control_frame, text="Chưa chọn file", foreground="gray")
        self.file_label.pack(pady=5, fill=tk.X)

        # Size info label
        self.size_label = ttk.Label(control_frame, text="", foreground="gray")
        self.size_label.pack(pady=2, fill=tk.X)

        # Size standardization frame
        size_frame = ttk.LabelFrame(control_frame, text="Chuẩn hóa kích thước", padding="5")
        size_frame.pack(pady=5, fill=tk.X)

        # Standard size display
        size_info = ttk.Label(size_frame, text=f"Kích thước chuẩn: {self.STANDARD_WIDTH}x{self.STANDARD_HEIGHT}px",
                              foreground="blue")
        size_info.pack(pady=2)

        # Resize option
        self.auto_resize_var = tk.BooleanVar(value=True)
        resize_check = ttk.Checkbutton(size_frame, text="Tự động resize về kích thước chuẩn",
                                       variable=self.auto_resize_var)
        resize_check.pack(pady=2)

        # Parameters frame
        param_frame = ttk.LabelFrame(control_frame, text="Tham số tối ưu cho cam (800x600px)", padding="5")
        param_frame.pack(pady=10, fill=tk.X)

        # DP parameter - Tối ưu cho cam
        ttk.Label(param_frame, text="DP:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.dp_var = tk.DoubleVar(value=1.2)  # Giảm để nhạy hơn với cam
        ttk.Scale(param_frame, from_=1.0, to=3.0, variable=self.dp_var, orient=tk.HORIZONTAL).grid(row=0, column=1,
                                                                                                   sticky=(tk.W, tk.E),
                                                                                                   padx=5)
        self.dp_label = ttk.Label(param_frame, text="1.20")
        self.dp_label.grid(row=0, column=2, padx=5)

        # Min Distance - Cho phép cam gần nhau hơn
        ttk.Label(param_frame, text="Min Distance:").grid(row=1, column=0, sticky=tk.W, padx=5)
        self.min_dist_var = tk.IntVar(value=30)  # Giảm để phát hiện cam gần nhau
        ttk.Scale(param_frame, from_=10, to=100, variable=self.min_dist_var, orient=tk.HORIZONTAL).grid(row=1, column=1,
                                                                                                        sticky=(tk.W,
                                                                                                                tk.E),
                                                                                                        padx=5)
        self.min_dist_label = ttk.Label(param_frame, text="30")
        self.min_dist_label.grid(row=1, column=2, padx=5)

        # Param1 - Tăng để giảm nhiễu
        ttk.Label(param_frame, text="Param1 (Canny High):").grid(row=2, column=0, sticky=tk.W, padx=5)
        self.param1_var = tk.IntVar(value=100)  # Tăng để phát hiện edge tốt hơn
        ttk.Scale(param_frame, from_=50, to=200, variable=self.param1_var, orient=tk.HORIZONTAL).grid(row=2, column=1,
                                                                                                      sticky=(tk.W,
                                                                                                              tk.E),
                                                                                                      padx=5)
        self.param1_label = ttk.Label(param_frame, text="100")
        self.param1_label.grid(row=2, column=2, padx=5)

        # Param2 - Tối ưu cho hình tròn cam
        ttk.Label(param_frame, text="Param2 (Accumulator):").grid(row=3, column=0, sticky=tk.W, padx=5)
        self.param2_var = tk.IntVar(value=25)  # Giảm nhẹ để nhạy hơn với cam
        ttk.Scale(param_frame, from_=10, to=60, variable=self.param2_var, orient=tk.HORIZONTAL).grid(row=3, column=1,
                                                                                                     sticky=(tk.W,
                                                                                                             tk.E),
                                                                                                     padx=5)
        self.param2_label = ttk.Label(param_frame, text="25")
        self.param2_label.grid(row=3, column=2, padx=5)

        # Min Radius - Kích thước cam nhỏ nhất
        ttk.Label(param_frame, text="Min Radius:").grid(row=4, column=0, sticky=tk.W, padx=5)
        self.min_radius_var = tk.IntVar(value=15)  # Cam nhỏ nhất
        ttk.Scale(param_frame, from_=5, to=80, variable=self.min_radius_var, orient=tk.HORIZONTAL).grid(row=4, column=1,
                                                                                                        sticky=(tk.W,
                                                                                                                tk.E),
                                                                                                        padx=5)
        self.min_radius_label = ttk.Label(param_frame, text="15")
        self.min_radius_label.grid(row=4, column=2, padx=5)

        ttk.Label(param_frame, text="Max Radius:").grid(row=5, column=0, sticky=tk.W, padx=5)
        self.max_radius_var = tk.IntVar(value=80)  # Tăng cho cam lớn
        ttk.Scale(param_frame, from_=30, to=150, variable=self.max_radius_var, orient=tk.HORIZONTAL).grid(row=5,
                                                                                                          column=1,
                                                                                                          sticky=(tk.W,
                                                                                                                  tk.E),
                                                                                                          padx=5)
        self.max_radius_label = ttk.Label(param_frame, text="80")
        self.max_radius_label.grid(row=5, column=2, padx=5)

        # Configure column weights for parameter frame
        param_frame.columnconfigure(1, weight=1)

        # Bind scale events to update labels
        self.dp_var.trace('w', lambda *args: self.dp_label.config(text=f"{self.dp_var.get():.2f}"))
        self.min_dist_var.trace('w', lambda *args: self.min_dist_label.config(text=str(self.min_dist_var.get())))
        self.param1_var.trace('w', lambda *args: self.param1_label.config(text=str(self.param1_var.get())))
        self.param2_var.trace('w', lambda *args: self.param2_label.config(text=str(self.param2_var.get())))
        self.min_radius_var.trace('w', lambda *args: self.min_radius_label.config(text=str(self.min_radius_var.get())))
        self.max_radius_var.trace('w', lambda *args: self.max_radius_label.config(text=str(self.max_radius_var.get())))

        # Process button
        self.process_btn = ttk.Button(control_frame, text="Phát hiện CAM 🍊",
                                      command=self.process_image, state=tk.DISABLED)
        self.process_btn.pack(pady=10, fill=tk.X)

        # Save button
        self.save_btn = ttk.Button(control_frame, text="Lưu kết quả",
                                   command=self.save_result, state=tk.DISABLED)
        self.save_btn.pack(pady=5, fill=tk.X)

        # Reset button
        ttk.Button(control_frame, text="Reset tham số", command=self.reset_parameters).pack(pady=5, fill=tk.X)

        # Additional info
        info_frame = ttk.LabelFrame(control_frame, text="Thông tin", padding="5")
        info_frame.pack(pady=5, fill=tk.X)

        ttk.Label(info_frame, text="• Tham số được tối ưu cho ảnh 800x600px",
                  font=("Arial", 8)).pack(anchor=tk.W)
        ttk.Label(info_frame, text="• Bán kính cam thường: 15-80px",
                  font=("Arial", 8)).pack(anchor=tk.W)
        ttk.Label(info_frame, text="• Tự động resize giúp kết quả ổn định",
                  font=("Arial", 8), foreground="blue").pack(anchor=tk.W)

        # Results info
        self.info_label = ttk.Label(control_frame, text="", foreground="blue")
        self.info_label.pack(pady=5, fill=tk.X)

        # Image display frame
        image_frame = ttk.LabelFrame(main_frame, text="Hiển thị ảnh", padding="10")
        image_frame.grid(row=0, column=1, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)

        # Canvas for image display
        self.canvas = tk.Canvas(image_frame, bg="white", width=600, height=600)
        self.canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Scrollbars for canvas
        h_scroll = ttk.Scrollbar(image_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        h_scroll.grid(row=1, column=0, sticky=(tk.W, tk.E))
        v_scroll = ttk.Scrollbar(image_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        v_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))

        self.canvas.configure(xscrollcommand=h_scroll.set, yscrollcommand=v_scroll.set)

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("All files", "*.*")
            ]
        )

        if file_path:
            self.image_path = file_path
            filename = os.path.basename(file_path)
            self.file_label.config(text=f"File: {filename}", foreground="black")
            self.process_btn.config(state=tk.NORMAL)
            self.load_and_display_original()

    def load_and_display_original(self):
        try:
            # Load original image
            original = cv2.imread(self.image_path)
            if original is None:
                raise Exception("Không thể đọc ảnh!")
            orig_height, orig_width = original.shape[:2]
            if self.auto_resize_var.get():
                scale_w = self.STANDARD_WIDTH / orig_width
                scale_h = self.STANDARD_HEIGHT / orig_height
                self.resize_scale = min(scale_w, scale_h)
                new_width = int(orig_width * self.resize_scale)
                new_height = int(orig_height * self.resize_scale)
                # Resize image
                self.original_img = cv2.resize(original, (new_width, new_height),
                                               interpolation=cv2.INTER_AREA)

                # Update size info
                self.size_label.config(
                    text=f"Gốc: {orig_width}x{orig_height} → Chuẩn: {new_width}x{new_height} (scale: {self.resize_scale:.3f})",
                    foreground="green"
                )
            else:
                self.original_img = original.copy()
                self.resize_scale = 1.0
                self.size_label.config(
                    text=f"Kích thước gốc: {orig_width}x{orig_height} (không resize)",
                    foreground="orange"
                )

            # Display image
            self.display_image(self.original_img)
            self.info_label.config(text="Ảnh đã được tải và chuẩn hóa kích thước")

        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể tải ảnh: {str(e)}")

    def process_image(self):
        if self.original_img is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return

        try:
            img = self.original_img.copy()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (11, 11), 4)
            gray = cv2.equalizeHist(gray)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            circles = cv2.HoughCircles(
                gray,
                cv2.HOUGH_GRADIENT,
                dp=self.dp_var.get(),
                minDist=self.min_dist_var.get(),
                param1=self.param1_var.get(),
                param2=self.param2_var.get(),
                minRadius=self.min_radius_var.get(),
                maxRadius=self.max_radius_var.get()
            )

            circle_count = 0
            if circles is not None:
                circles = np.uint16(np.around(circles))
                circle_count = len(circles[0, :])
                for i in circles[0, :]:
                    center_x, center_y, radius = int(i[0]), int(i[1]), int(i[2])
                    cv2.circle(img, (center_x, center_y), radius, (0, 255, 0), 3)
                    cv2.circle(img, (center_x, center_y), 3, (0, 0, 255), 4)
                    cv2.line(img, (center_x, center_y),
                             (center_x + radius, center_y), (255, 0, 0), 2)

            self.processed_img = img
            self.display_image(img)

            # Update info with size information
            if circle_count > 0:
                avg_radius = np.mean([i[2] for i in circles[0, :]])
                self.info_label.config(
                    text=f"🍊 Phát hiện {circle_count} quả cam! Bán kính TB: {avg_radius:.1f}px",
                    foreground="orange"
                )
            else:
                self.info_label.config(text="Không phát hiện được cam nào", foreground="red")
            self.save_btn.config(state=tk.NORMAL)

        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi xử lý ảnh: {str(e)}")

    def display_image(self, cv_image):
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        #Resize image if too large
        height, width = rgb_image.shape[:2]
        max_size = 800
        if width > max_size or height > max_size:
            scale = min(max_size / width, max_size / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            rgb_image = cv2.resize(rgb_image, (new_width, new_height))

        pil_image = Image.fromarray(rgb_image)
        photo = ImageTk.PhotoImage(pil_image)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self.canvas.image = photo

    def save_result(self):
        if self.processed_img is None:
            messagebox.showwarning("Cảnh báo", "Chưa có kết quả để lưu!")
            return
        file_path = filedialog.asksaveasfilename(
            title="Lưu kết quả",
            defaultextension=".jpg",
            filetypes=[
                ("JPEG files", "*.jpg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        if file_path:
            try:
                cv2.imwrite(file_path, self.processed_img)
                messagebox.showinfo("Thành công", "Đã lưu kết quả thành công!")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể lưu file: {str(e)}")

    def reset_parameters(self):
        #tham số cố định, reset để trở về
        self.dp_var.set(1.33)
        self.min_dist_var.set(80)
        self.param1_var.set(100)
        self.param2_var.set(25)
        self.min_radius_var.set(20)
        self.max_radius_var.set(80)

def main():
    root = tk.Tk()
    app = CircleDetectionApp(root)
    root.mainloop()
if __name__ == "__main__":
    main()
