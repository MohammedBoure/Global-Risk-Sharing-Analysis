import os
from fpdf import FPDF

# ==========================================
# 1. PDF CLASS DEFINITION (Academic Format)
# ==========================================
class AcademicReport(FPDF):
    def header(self):
        # Header title
        self.set_font('Helvetica', 'B', 14)
        self.cell(0, 8, 'HW2 - Topics in Economic Policy', ln=True, align='C')
        self.set_font('Helvetica', 'I', 11)
        self.cell(0, 6, 'I. SYNCHRONIZATION AND RISK-SHARING', ln=True, align='C')
        self.ln(5)

    def footer(self):
        # Footer with page number
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 9)
        self.cell(0, 10, f'Page {self.page_no()}', align='C')

    def add_student_info(self, name, surname, matricola):
        self.set_font('Helvetica', 'B', 11)
        self.cell(0, 6, f'Name/Surname: {name} {surname}', ln=False, align='L')
        self.cell(0, 6, f'Matricola: {matricola}', ln=True, align='R')
        self.line(10, self.get_y() + 2, 200, self.get_y() + 2)
        self.ln(8)

    def question_title(self, title):
        self.set_font('Helvetica', 'B', 11)
        self.set_fill_color(240, 240, 240)
        self.multi_cell(0, 8, title, fill=True)
        self.ln(2)

    def answer_body(self, text):
        self.set_font('Helvetica', '', 11)
        self.multi_cell(0, 6, text)
        self.ln(4)

# ==========================================
# 2. REPORT CONTENT
# ==========================================
# You can change these details before running
STUDENT_NAME = "mohamed cherif"
STUDENT_SURNAME = "boumena"
MATRICOLA = "0830109"

# --- Q1 Content ---
q1_title = "1) Compute the measure of business cycle synchronization based on GDP growth. Distinguish between advanced and developing economies. Check how it has changed over time and during COVID-19."
q1_ans = (
    "To measure synchronization, we analyzed the deviation of individual country growth from the world average. "
    "The synchronization measure is calculated as the negative absolute difference between a country's GDP growth "
    "and the world's GDP growth. Values closer to zero indicate higher synchronization.\n\n"
    "Historically, both Advanced and Developing economies show cyclical patterns, but Advanced economies generally "
    "exhibit more stable synchronization. During the COVID-19 shock (highlighted in red), synchronization dropped "
    "sharply and abruptly across all economies. This reflects the unprecedented, asymmetric nature of global lockdowns, "
    "which heavily disrupted standard business cycles."
)

# --- Q2 Content ---
q2_title = "2) Compute the measure of synchronization based on uncertainty (WUI). Distinguish between advanced and developing economies. Check how it has changed over time and during COVID-19."
q2_ans = (
    "Using the World Uncertainty Index (WUI), we computed the synchronization of uncertainty across economies. "
    "The trend demonstrates that uncertainty shocks tend to be globally transmitted. "
    "Particularly during the COVID-19 pandemic, the graph shows a massive negative spike. "
    "This indicates that uncertainty levels diverged drastically and suddenly from the historical global mean, "
    "affecting both Advanced and Developing economies before beginning to normalize in subsequent years."
)

# --- Q3 & Q4 Content ---
q3_q4_title = "3 & 4) Estimate the risk-sharing equation and compute Beta^u for the world as a whole, advanced economies, and developing economies."
q3_q4_ans = (
    "We estimated the panel data regression with country fixed effects, using the change in Log Consumption "
    "as the dependent variable and the change in Log GDP as the independent variable. The coefficient Beta^u "
    "represents the amount of the economic shock that is NOT smoothed in the economy.\n\n"
    "Regression Results:\n"
    "- The World: Beta^u = 0.6065 (approx. 60.6% of income shocks pass into consumption)\n"
    "- Advanced Economies: Beta^u = 0.5466\n"
    "- Developing Economies: Beta^u = 0.6269\n\n"
    "These findings confirm that Advanced economies possess deeper financial markets and robust social safety nets, "
    "allowing them to smooth out a larger portion of income shocks compared to Developing economies."
)

# --- Q5 Content ---
q5_title = "5) How has Beta^u changed over time? Including during COVID-19?"
q5_ans = (
    "To trace the evolution of Beta^u over time, we applied a 7-year rolling window panel regression. "
    "The resulting graph illustrates that risk-sharing capabilities fluctuate over the decades. "
    "Advanced economies consistently maintain a lower Beta^u (better risk-sharing) than Developing economies.\n\n"
    "During the COVID-19 period (2020+), there is a visible disruption. The sheer magnitude of the income shock, "
    "combined with physical lockdowns that restricted normal consumption and borrowing channels, caused extreme "
    "volatility in the Beta^u coefficient, temporarily hindering standard risk-sharing mechanisms."
)

# ==========================================
# 3. GENERATE PDF
# ==========================================
print("Generating Academic PDF Report...")

pdf = AcademicReport()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()

# Add Student Info
pdf.add_student_info(STUDENT_NAME, STUDENT_SURNAME, MATRICOLA)

# --- Question 1 ---
pdf.question_title(q1_title)
pdf.answer_body(q1_ans)
if os.path.exists('Synchronization_GDP_Trend.png'):
    # Center the image
    pdf.image('Synchronization_GDP_Trend.png', x=20, w=170)
    pdf.ln(5)

# --- Question 2 ---
pdf.question_title(q2_title)
pdf.answer_body(q2_ans)
if os.path.exists('Synchronization_WUI_Trend.png'):
    pdf.image('Synchronization_WUI_Trend.png', x=20, w=170)
    pdf.ln(5)

pdf.add_page() # Force a new page for clean formatting

# --- Questions 3 & 4 ---
pdf.question_title(q3_q4_title)
pdf.answer_body(q3_q4_ans)

# --- Question 5 ---
pdf.question_title(q5_title)
pdf.answer_body(q5_ans)
if os.path.exists('Beta_Trend_Over_Time.png'):
    pdf.image('Beta_Trend_Over_Time.png', x=20, w=170)
    pdf.ln(5)

# Save the generated PDF
output_file = "HW2_Topics_Economic_Policy.pdf"
pdf.output(output_file)

print(f"Done! The assignment has been saved as '{output_file}'.")