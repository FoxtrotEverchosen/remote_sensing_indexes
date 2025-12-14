import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QComboBox, QVBoxLayout, QHBoxLayout, QFrame
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyQt5 Analysis App")
        self.resize(1000, 700)

        self.file_label = QLabel("Directory with required files: <none>")
        self.file_label.setWordWrap(True)

        self.choose_file_btn = QPushButton("Choose directory")
        self.choose_file_btn.clicked.connect(self.choose_directory)

        row1_layout = QHBoxLayout()
        row1_layout.addWidget(self.file_label, stretch=1)
        row1_layout.addWidget(self.choose_file_btn)

        # --- Row 2: Method selection ---
        method_label = QLabel("Method:")

        self.method_combo = QComboBox()
        self.method_combo.addItems([
            "NDVI",
            "EVI",
            "SAVI",
            "NDRE",
            "NDMI",
            "NDWI",
            "NDBI"
        ])

        row2_layout = QHBoxLayout()
        row2_layout.addWidget(method_label)
        row2_layout.addWidget(self.method_combo, stretch=1)

        self.calculate_btn = QPushButton("Calculate")
        self.calculate_btn.clicked.connect(self.calculate_and_show)

        self.map_area = QFrame()
        self.map_area.setFrameShape(QFrame.StyledPanel)
        self.map_area.setMinimumHeight(250)

        map_placeholder = QLabel("Calculated map will appear here")
        map_placeholder.setAlignment(Qt.AlignCenter)

        map_layout = QVBoxLayout(self.map_area)
        map_layout.addWidget(map_placeholder)

        main_layout = QVBoxLayout()
        main_layout.addLayout(row1_layout)
        main_layout.addLayout(row2_layout)
        main_layout.addWidget(self.calculate_btn)
        main_layout.addWidget(self.map_area, stretch=1)

        self.setLayout(main_layout)
        self.selected_path = None

    def choose_directory(self):
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Choose folder to analyze",
            ""
        )

        if folder_path:
            self.file_label.setText(f"Directory with required files: {folder_path}")
            self.selected_path = folder_path

    def calculate_and_show(self):
        selected_index = self.method_combo.currentText()
        if self.selected_path is None:
            return

        match selected_index:
            case "NDVI":
                image = calculate_ndvi(self.selected_path)
            case _:
                image = None

        if image:
            pix_image = cv2.imread(image)
            if pix_image is not None:
                self.show_image(pix_image)

        print(f"Calculating using {selected_index}")

    def show_image(self, image):
        pixmap = cv2_to_qpixmap(image)

        for i in reversed(range(self.map_area.layout().count())):
            widget = self.map_area.layout().itemAt(i).widget()
            if widget:
                widget.setParent(None)

        label = QLabel()
        label.setAlignment(Qt.AlignCenter)
        label.setPixmap(pixmap.scaled(
            self.map_area.width(),
            self.map_area.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        ))
        self.map_area.layout().addWidget(label)


def calculate_ndvi(path):
    nir_path = None
    red_path = None

    for file in os.listdir(path):
        if "B04" in file:
            red_path = os.path.join(path, file)
        elif "B08" in file:
            nir_path = os.path.join(path, file)

    if red_path is None or nir_path is None:
        return

    red = cv2.imread(red_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    nir = cv2.imread(nir_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    red /= 255.0
    nir /= 255.0

    ndvi = (nir - red) / (nir + red + 1e-6)
    ndvi_scaled = ((ndvi + 1) / 2 * 255).astype(np.uint8)
    ndvi_colored = cv2.cvtColor(ndvi_scaled, cv2.COLOR_GRAY2BGR)

    red_mask = ndvi < 0.0
    brown_mask = (ndvi >= 0.0) & (ndvi < 0.2)
    yellow_mask = (ndvi >= 0.2) & (ndvi < 0.5)
    lgreen_mask = (ndvi >= 0.5) & (ndvi < 0.7)
    dgreen_mask = (ndvi >= 0.7)

    ndvi_colored[red_mask] = [0, 0, 255]
    ndvi_colored[brown_mask] = [0, 144, 255]
    ndvi_colored[yellow_mask] = [0, 255, 255]
    ndvi_colored[lgreen_mask] = [144, 238, 144]
    ndvi_colored[dgreen_mask] = [0, 100, 0]

    output_file = os.path.join(path, "NDVI.jpg")
    cv2.imwrite(output_file, ndvi_colored)
    return output_file


def cv2_to_qpixmap(image):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)

    return QPixmap.fromImage(qimg)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
