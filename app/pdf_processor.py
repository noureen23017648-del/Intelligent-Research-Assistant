
import fitz
import pytesseract
from PIL import Image
import io


# Set the Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_text_from_pdf(pdf_file):

    document = fitz.open(
        stream=pdf_file.getvalue(),
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text().strip()

        # If the page has little or no text, use OCR
        if len(text) < 20:

            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2)
            )

            image = Image.open(
                io.BytesIO(pix.tobytes("png"))
            )

            text = pytesseract.image_to_string(
                image,
                lang="eng"
            ).strip()

        pages.append({
            "page_number": page_number,
            "text": text
        })

    document.close()

    return pages
