"""Build the assessment report after running solution.py and score.py."""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle, KeepTogether

root = Path(__file__).resolve().parent
r = json.loads((root / 'results.json').read_text())
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='SubtitleCustom', parent=styles['Normal'], fontSize=11, leading=15, textColor=colors.HexColor('#44616b'), spaceAfter=16))
styles['BodyText'].leading = 14
styles['BodyText'].spaceAfter = 8
styles['Heading2'].textColor = colors.HexColor('#064a56')
story = []
def p(text, style='BodyText'):
    story.append(Paragraph(text, styles[style]))
def heading(text):
    p(text, 'Heading2')
def table(rows, widths=None):
    cells = [[Paragraph(str(cell), styles['BodyText']) for cell in row] for row in rows]
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f0f1')),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#b8c8cb')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),1)]))
    story.append(t); story.append(Spacer(1,10))
def footer(canvas, doc):
    canvas.setFont('Helvetica',8); canvas.setFillColor(colors.grey)
    canvas.drawString(45,30,'Freight rate prediction assessment')
    canvas.drawRightString(550,30,str(doc.page))

p('Freight rate prediction assessment', 'Title')
p('Technical report | Sanjay Bhargav', 'SubtitleCustom')
heading('1. Objective and result')
p('The task is to predict posted freight rates for every one of 12,000 unlabeled loads and submit the results against the supplied load IDs. The labeled development set contains 48,000 loads. A separate fixed-input scenario requests daily predictions for December 2025. The final CSV passed the supplied scorer\'s structural checks; the scorer does not calculate final prediction accuracy because the final labels are not supplied.')
a=r['full']; b=r['chart']
p(f"On a chronological September–October holdout, the full-feature model achieved mean absolute error (MAE) of <b>${a['mae']:,.2f}</b>, root mean squared error (RMSE) of <b>${a['rmse']:,.2f}</b>, and weighted absolute percentage error (WAPE) of <b>{a['wape']:.2%}</b>. A constant median baseline achieved MAE of <b>${a['baseline_mae']:,.2f}</b>. These are development estimates, not scores on the final loads; early stopping used the same holdout and can make the reported estimate optimistic.")
heading('2. Data overview and exploratory findings')
table([['Dataset','Rows','Dates','Role'],['Labeled development','48,000','Jan 1–Oct 31, 2025','Model fitting and time-based evaluation'],['Unlabeled validation','12,000','Nov 1–Dec 31, 2025','Final submission predictions'],['Fixed December scenario','31','Dec 1–31, 2025','Chart, with only the date changing']], [115,53,125,220])
p('The labeled data includes pickup and delivery cities and coordinates, distance, equipment, weight, date, market index, quote signal and posted rate. There are 64 pickup and 64 delivery cities and three equipment types: 27,202 Dry Van, 12,045 Reefer and 8,753 Flatbed loads. Distance and posted rate have a Pearson correlation of 0.91, indicating that distance is a strong predictor; correlation alone does not establish a causal relationship.')
p('Posted rates are right-skewed: the median is $2,030.76, the 99th percentile is approximately $5,972.83, and the maximum is $25,533. The extreme upper tail helps explain why RMSE is considerably larger than MAE. No labeled rows were removed solely because their rates were high: an unusual rate may represent a real load rather than a data error.')
heading('3. Data quality and safeguards')
table([['Check','Development data','Final validation data / handling'],['Load IDs','48,000 unique; no missing IDs','12,000 unique; IDs match the template one-to-one; no overlap with training IDs'],['Weight','300 missing; 292 nonpositive','165 missing; 145 nonpositive. Nonpositive weights are converted to missing in both sets.'],['Market index','374 missing','249 missing. Missing numeric values are handled by CatBoost.'],['Target','No missing or nonpositive posted rates','Unavailable in final data; cannot measure final accuracy locally.'],['Rows and dates','No exact duplicate rows; parsed dates','No exact duplicate rows; all final dates follow the labeled period.']], [92,195,226])
p('The pipeline checks ID uniqueness, template membership, target validity and date ordering. It excludes load_id from the predictors so that arbitrary row identifiers are not learned. Positive rates are enforced in output, and the template is merged with predictions by ID rather than relying on row order. Input column names and types are prepared consistently for training and inference.')
heading('4. Split and validation design')
p(f"Because final loads occur after the labeled period, a random row split would mix future and past observations and could overstate deployment performance. The development data is split by date: January 1–August 31 for fitting ({r['training_rows']:,} rows) and September 1–October 31 for validation ({r['holdout_rows']:,} rows). The two-month holdout mirrors the length of the final November–December period. All rows for a date fall on the same side of the split.")
p('MAE is the mean absolute dollar error; RMSE is the square root of mean squared dollar error and gives larger errors greater weight. WAPE is the sum of absolute errors divided by the sum of actual rates. The comparison baseline is the median posted rate in the training portion, applied to every holdout load. It is a simple sanity check rather than a competitive freight-pricing baseline.')
p('The holdout labels determine the early-stopping iteration and are then used for the reported evaluation. Consequently, the estimates are not an untouched test result. After selecting the iteration count, each model is refit on all 48,000 labeled loads before generating final predictions. Final labels were never available to the model.')
heading('5. Features and model')
p('The full model is a CatBoost gradient-boosted tree regressor trained with an MAE objective, a fixed random seed, depth 7 and learning rate 0.05. Categorical inputs are pickup, delivery and equipment. Numeric inputs include distance, cleaned weight, coordinates, market index and quote signal, as well as quote signal multiplied by distance. Date is represented by day of week, month and sine/cosine of day of year. These features allow nonlinear relationships and interactions while keeping preprocessing identical at inference.')
p('CatBoost is suitable here because it handles categorical locations and missing numeric data directly and can learn nonlinear effects without a separate one-hot encoding pipeline. The MAE objective focuses on typical absolute dollar error and is less sensitive to extreme targets than a squared-error objective. This was a practical model choice; the assessment did not include a broad comparison of model families or an extensive hyperparameter search.')
heading('6. Holdout results and error analysis')
table([['Model','MAE','RMSE','WAPE','Iterations'],['Full inputs',f"${a['mae']:,.2f}",f"${a['rmse']:,.2f}",f"{a['wape']:.2%}",str(a['best_iterations'])],['Chart inputs only',f"${b['mae']:,.2f}",f"${b['rmse']:,.2f}",f"{b['wape']:.2%}",str(b['best_iterations'])],['Training median baseline',f"${a['baseline_mae']:,.2f}",'—','—','—']], [165,90,90,75,93])
p('A diagnostic refit of the full holdout model at the selected 295 iterations shows that the upper tail drives much of the error. Among 9,422 holdout loads at or below the training-period 99th percentile of rate, MAE was $91.29 and RMSE was $243.10. Among 101 above that threshold, MAE was $3,656.12 and RMSE was $5,741.92. These groups are defined using actual target values for retrospective analysis; they cannot be selected in advance when predicting an unlabeled load.')
p('There is also a geographic shift: 1,447 final loads have at least one pickup or delivery city absent from the labeled data. Eight city names are new: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk and San Diego. No holdout load had a city absent from the January–August training portion, so the reported holdout metrics do not directly measure performance on this unseen-city group. The full model can still use the supplied coordinates and other features, but accuracy for these loads remains uncertain.')
heading('7. Fixed December chart')
p('The supplied chart scenario fixes pickup to Lexington, delivery to Fort Wayne, distance to 360 miles, equipment to Dry Van and weight to 32,000 lb, varying only the date. It does not contain coordinates, market index or quote signal. Therefore, a second CatBoost model is trained and evaluated using only pickup, delivery, distance, equipment, weight and the derived date features. Its holdout MAE was $149.59; this is not directly comparable as a causal measurement of the missing features because the models were independently trained and tuned.')
p('The 31 generated chart predictions range from approximately $806.82 to $837.00. Variations reflect the date features learned by the limited-input model; the chart does not incorporate observed December market conditions. December is beyond the training period, and the model cannot extrapolate future market shocks from signals that are not provided.')
story.append(Image(str(root/'scorer_results/candidate_december.png'), width=510, height=227, kind='proportional'))
p('Figure 1. Fixed-input December predictions generated and validated by the supplied score.py.', 'Italic')
heading('8. Reproduction and limitations')
p('Run the commands in readme.md: install requirements, execute solution.py, run score.py against validation_predictions.csv and december_predictions.csv, then run report.py. The scoring script confirms exactly 12,000 expected IDs, finite positive predictions, and the 31 specified December inputs; it generates the chart above. results.json records the holdout metrics. The final file has exactly load_id and predicted_rate columns.')
p('The principal limitations are the single temporal holdout, reuse of that holdout for early stopping, unseen final-set cities, and large errors in the extreme rate tail. A stronger follow-up would evaluate multiple rolling time splits, reserve a final untouched period, test geographic holdouts, compare robust and tail-focused objectives, and investigate unusually high rates before making additional cleaning decisions. Those checks were not performed here and no final-set accuracy is claimed.')
SimpleDocTemplate(str(root/'assessment_report.pdf'), pagesize=(595.276,841.89), leftMargin=41, rightMargin=41, topMargin=42, bottomMargin=45, title='Freight rate prediction assessment').build(story, onFirstPage=footer, onLaterPages=footer)
