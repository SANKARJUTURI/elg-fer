# ELG-FER · Epoch 4

FER = FER2013, RAF = RAF-DB Basic (Kaggle), CK = CK+48 (Kaggle). All scores below use test partitions. CK has no neutral targets. Macro metrics average supported classes. Pooled metrics combine predictions across images. Transfer pools only the two other datasets for each single-source run.

The full model started from the class-balanced FER and CK checkpoint and trained on RAF for four epochs. Each single-source run started from ImageNet initialization and trained for four epochs. The fourth epoch was evaluated regardless of the validation ranking.

|Training | Test | Images | Correct | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|full|FER|3589|1834|51.10%|45.67%|50.56%|44.43%|49.78%|
|full|RAF|3068|2431|79.24%|70.76%|70.47%|69.99%|79.04%|
|full|CK|135|83|61.48%|48.02%|52.92%|49.93%|58.05%|
|full|Pooled|6792|4348|64.02%|56.17%|56.40%|55.24%|63.17%|
|FER|FER|3589|2225|61.99%|61.36%|57.28%|58.70%|61.71%|
|FER|RAF|3068|1893|61.70%|51.40%|44.95%|41.92%|59.64%|
|FER|CK|135|85|62.96%|69.07%|61.11%|60.95%|65.71%|
|FER|Pooled|6792|4203|61.88%|59.76%|50.83%|52.03%|61.33%|
|FER|Transfer|3203|1978|61.75%|57.01%|46.61%|44.92%|60.30%|
|RAF|FER|3589|1410|39.29%|34.27%|34.76%|32.39%|37.86%|
|RAF|RAF|3068|2335|76.11%|66.71%|69.26%|67.04%|76.35%|
|RAF|CK|135|74|54.81%|47.52%|49.21%|47.42%|54.60%|
|RAF|Pooled|6792|3819|56.23%|49.44%|48.94%|47.80%|55.51%|
|RAF|Transfer|3724|1484|39.85%|35.34%|36.84%|33.97%|38.18%|
|CK|FER|3589|795|22.15%|21.15%|23.07%|18.22%|19.60%|
|CK|RAF|3068|396|12.91%|16.37%|16.35%|7.69%|5.84%|
|CK|CK|135|111|82.22%|83.25%|75.74%|75.70%|82.48%|
|CK|Pooled|6792|1302|19.17%|21.84%|21.31%|16.67%|15.88%|
|CK|Transfer|6657|1191|17.89%|19.99%|19.05%|14.63%|14.51%|
|All six directions|Transfer|13584|4653|34.25%|31.70%|29.49%|29.13%|35.91%|

## full → FER

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|59.33%|32.38%|41.90%|491|
|disgust|13.93%|61.82%|22.74%|55|
|fear|36.04%|25.19%|29.65%|528|
|happiness|68.27%|83.73%|75.22%|879|
|sadness|47.29%|33.84%|39.45%|594|
|surprise|47.19%|76.68%|58.42%|416|
|neutral|47.64%|40.26%|43.64%|626|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|159|64|57|40|55|60|56|
|disgust|5|34|5|3|5|3|0|
|fear|30|38|133|55|95|119|58|
|happiness|24|12|41|736|18|35|13|
|sadness|26|45|45|85|201|48|144|
|surprise|4|3|46|31|7|319|6|
|neutral|20|48|42|128|44|92|252|

## full → RAF

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|69.01%|72.84%|70.87%|162|
|disgust|60.91%|41.88%|49.63%|160|
|fear|44.34%|63.51%|52.22%|74|
|happiness|89.48%|92.57%|91.00%|1185|
|sadness|81.89%|67.15%|73.79%|478|
|surprise|78.42%|78.42%|78.42%|329|
|neutral|71.25%|76.91%|73.97%|680|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|118|8|6|10|6|4|10|
|disgust|18|67|4|17|13|4|37|
|fear|2|0|47|6|3|9|7|
|happiness|13|3|6|1097|7|9|50|
|sadness|5|12|16|37|321|7|80|
|surprise|6|3|19|10|6|258|27|
|neutral|9|17|8|49|36|38|523|

## full → CK

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|10.00%|4.17%|5.88%|24|
|disgust|52.78%|63.33%|57.58%|30|
|fear|30.00%|25.00%|27.27%|12|
|happiness|85.71%|100.00%|92.31%|24|
|sadness|25.00%|33.33%|28.57%|9|
|surprise|84.62%|91.67%|88.00%|36|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|1|15|0|2|6|0|0|
|disgust|9|19|0|2|0|0|0|
|fear|0|0|3|0|3|6|0|
|happiness|0|0|0|24|0|0|0|
|sadness|0|2|4|0|3|0|0|
|surprise|0|0|3|0|0|33|0|
|neutral|0|0|0|0|0|0|0|

## full → Pooled

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|61.92%|41.06%|49.38%|677|
|disgust|30.77%|48.98%|37.80%|245|
|fear|37.73%|29.80%|33.30%|614|
|happiness|79.63%|88.94%|84.03%|2088|
|sadness|63.33%|48.57%|54.97%|1081|
|surprise|58.43%|78.10%|66.85%|781|
|neutral|61.36%|59.34%|60.33%|1306|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|278|87|63|52|67|64|66|
|disgust|32|120|9|22|18|7|37|
|fear|32|38|183|61|101|134|65|
|happiness|37|15|47|1857|25|44|63|
|sadness|31|59|65|122|525|55|224|
|surprise|10|6|68|41|13|610|33|
|neutral|29|65|50|177|80|130|775|

## FER → FER

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|57.24%|53.16%|55.12%|491|
|disgust|65.79%|45.45%|53.76%|55|
|fear|42.25%|34.09%|37.74%|528|
|happiness|83.37%|87.26%|85.27%|879|
|sadness|47.40%|58.42%|52.34%|594|
|surprise|75.62%|58.17%|65.76%|416|
|neutral|57.82%|64.38%|60.92%|626|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|261|6|45|15|99|7|58|
|disgust|16|25|9|0|3|0|2|
|fear|69|3|180|24|141|39|72|
|happiness|21|2|17|767|22|20|30|
|sadness|43|2|45|37|347|4|116|
|surprise|15|0|103|33|7|242|16|
|neutral|31|0|27|44|113|8|403|

## FER → RAF

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|37.13%|70.37%|48.61%|162|
|disgust|30.00%|1.88%|3.53%|160|
|fear|17.39%|16.22%|16.78%|74|
|happiness|84.89%|80.59%|82.68%|1185|
|sadness|47.69%|58.37%|52.49%|478|
|surprise|90.77%|17.93%|29.95%|329|
|neutral|51.93%|69.26%|59.36%|680|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|114|2|1|17|16|0|12|
|disgust|48|3|4|15|49|0|41|
|fear|23|0|12|19|9|4|7|
|happiness|21|4|6|955|48|2|149|
|sadness|41|1|13|49|279|0|95|
|surprise|34|0|29|39|36|59|132|
|neutral|26|0|4|31|148|0|471|

## FER → CK

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|26.09%|25.00%|25.53%|24|
|disgust|100.00%|33.33%|50.00%|30|
|fear|66.67%|50.00%|57.14%|12|
|happiness|100.00%|100.00%|100.00%|24|
|sadness|30.00%|66.67%|41.38%|9|
|surprise|91.67%|91.67%|91.67%|36|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|6|0|2|0|10|0|6|
|disgust|17|10|0|0|0|0|3|
|fear|0|0|6|0|3|3|0|
|happiness|0|0|0|24|0|0|0|
|sadness|0|0|0|0|6|0|3|
|surprise|0|0|1|0|1|33|1|
|neutral|0|0|0|0|0|0|0|

## FER → Pooled

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|48.47%|56.28%|52.08%|677|
|disgust|65.52%|15.51%|25.08%|245|
|fear|39.29%|32.25%|35.42%|614|
|happiness|84.39%|83.62%|84.00%|2088|
|sadness|47.27%|58.46%|52.27%|1081|
|surprise|79.33%|42.77%|55.57%|781|
|neutral|54.05%|66.92%|59.80%|1306|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|381|8|48|32|125|7|76|
|disgust|81|38|13|15|52|0|46|
|fear|92|3|198|43|153|46|79|
|happiness|42|6|23|1746|70|22|179|
|sadness|84|3|58|86|632|4|214|
|surprise|49|0|133|72|44|334|149|
|neutral|57|0|31|75|261|8|874|

## FER → Transfer

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|36.36%|64.52%|46.51%|186|
|disgust|65.00%|6.84%|12.38%|190|
|fear|23.08%|20.93%|21.95%|86|
|happiness|85.20%|80.98%|83.04%|1209|
|sadness|47.11%|58.52%|52.20%|487|
|surprise|91.09%|25.21%|39.48%|365|
|neutral|51.20%|69.26%|58.88%|680|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|120|2|3|17|26|0|18|
|disgust|65|13|4|15|49|0|44|
|fear|23|0|18|19|12|7|7|
|happiness|21|4|6|979|48|2|149|
|sadness|41|1|13|49|285|0|98|
|surprise|34|0|30|39|37|92|133|
|neutral|26|0|4|31|148|0|471|

## RAF → FER

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|40.65%|17.72%|24.68%|491|
|disgust|6.58%|27.27%|10.60%|55|
|fear|23.24%|25.00%|24.09%|528|
|happiness|52.64%|75.88%|62.16%|879|
|sadness|39.45%|26.43%|31.65%|594|
|surprise|41.88%|43.99%|42.91%|416|
|neutral|35.43%|27.00%|30.64%|626|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|87|66|93|87|54|37|67|
|disgust|10|15|3|17|6|2|2|
|fear|21|25|132|133|79|78|60|
|happiness|31|23|65|667|31|25|37|
|sadness|18|45|88|124|157|43|119|
|surprise|13|3|107|81|6|183|23|
|neutral|34|51|80|158|65|69|169|

## RAF → RAF

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|68.99%|67.28%|68.12%|162|
|disgust|39.39%|56.88%|46.55%|160|
|fear|39.37%|67.57%|49.75%|74|
|happiness|86.48%|92.32%|89.31%|1185|
|sadness|77.78%|64.44%|70.48%|478|
|surprise|79.79%|69.60%|74.35%|329|
|neutral|75.17%|66.76%|70.72%|680|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|109|15|9|15|6|3|5|
|disgust|12|91|4|21|12|0|20|
|fear|3|2|50|7|2|6|4|
|happiness|5|26|3|1094|6|10|41|
|sadness|15|22|13|53|308|4|63|
|surprise|8|12|45|11|7|229|17|
|neutral|6|63|3|64|55|35|454|

## RAF → CK

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|21.43%|12.50%|15.79%|24|
|disgust|67.86%|63.33%|65.52%|30|
|fear|15.00%|25.00%|18.75%|12|
|happiness|75.00%|100.00%|85.71%|24|
|sadness|27.27%|33.33%|30.00%|9|
|surprise|78.57%|61.11%|68.75%|36|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|3|9|0|2|8|0|2|
|disgust|8|19|0|3|0|0|0|
|fear|0|0|3|3|0|6|0|
|happiness|0|0|0|24|0|0|0|
|sadness|3|0|3|0|3|0|0|
|surprise|0|0|14|0|0|22|0|
|neutral|0|0|0|0|0|0|0|

## RAF → Pooled

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|51.55%|29.39%|37.44%|677|
|disgust|25.67%|51.02%|34.15%|245|
|fear|25.87%|30.13%|27.84%|614|
|happiness|69.62%|85.49%|76.74%|2088|
|sadness|58.14%|43.29%|49.63%|1081|
|surprise|57.71%|55.57%|56.62%|781|
|neutral|57.53%|47.70%|52.16%|1306|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|199|90|102|104|68|40|74|
|disgust|30|125|7|41|18|2|22|
|fear|24|27|185|143|81|90|64|
|happiness|36|49|68|1785|37|35|78|
|sadness|36|67|104|177|468|47|182|
|surprise|21|15|166|92|13|434|40|
|neutral|40|114|83|222|120|104|623|

## RAF → Transfer

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|39.47%|17.48%|24.23%|515|
|disgust|13.28%|40.00%|19.94%|85|
|fear|22.96%|25.00%|23.94%|540|
|happiness|53.19%|76.52%|62.76%|903|
|sadness|39.12%|26.53%|31.62%|603|
|surprise|44.09%|45.35%|44.71%|452|
|neutral|35.28%|27.00%|30.59%|626|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|90|75|93|89|62|37|69|
|disgust|18|34|3|20|6|2|2|
|fear|21|25|135|136|79|84|60|
|happiness|31|23|65|691|31|25|37|
|sadness|21|45|91|124|160|43|119|
|surprise|13|3|121|81|6|205|23|
|neutral|34|51|80|158|65|69|169|

## CK → FER

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|12.74%|17.72%|14.82%|491|
|disgust|2.48%|10.91%|4.04%|55|
|fear|11.75%|13.45%|12.54%|528|
|happiness|66.67%|15.24%|24.81%|879|
|sadness|21.16%|35.69%|26.57%|594|
|surprise|33.26%|68.51%|44.78%|416|
|neutral|0.00%|0.00%|0.00%|626|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|87|50|75|13|156|110|0|
|disgust|16|6|9|3|13|8|0|
|fear|98|40|71|15|160|144|0|
|happiness|152|60|265|134|169|99|0|
|sadness|139|52|69|20|212|102|0|
|surprise|33|4|33|2|59|285|0|
|neutral|158|30|82|14|233|109|0|

## CK → RAF

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|3.67%|12.35%|5.66%|162|
|disgust|6.17%|3.12%|4.15%|160|
|fear|10.47%|27.03%|15.09%|74|
|happiness|66.67%|1.18%|2.32%|1185|
|sadness|15.14%|69.87%|24.89%|478|
|surprise|12.50%|0.91%|1.70%|329|
|neutral|0.00%|0.00%|0.00%|680|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|20|3|22|1|116|0|0|
|disgust|35|5|5|0|115|0|0|
|fear|6|0|20|0|48|0|0|
|happiness|215|32|58|14|858|8|0|
|sadness|79|12|44|1|334|8|0|
|surprise|37|5|15|1|268|3|0|
|neutral|153|24|27|4|467|5|0|

## CK → CK

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|80.77%|87.50%|84.00%|24|
|disgust|100.00%|76.67%|86.79%|30|
|fear|42.86%|75.00%|54.55%|12|
|happiness|84.00%|87.50%|85.71%|24|
|sadness|100.00%|33.33%|50.00%|9|
|surprise|91.89%|94.44%|93.15%|36|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|21|0|3|0|0|0|0|
|disgust|3|23|0|4|0|0|0|
|fear|0|0|9|0|0|3|0|
|happiness|0|0|3|21|0|0|0|
|sadness|0|0|6|0|3|0|0|
|surprise|2|0|0|0|0|34|0|
|neutral|0|0|0|0|0|0|0|

## CK → Pooled

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|10.21%|18.91%|13.26%|677|
|disgust|9.83%|13.88%|11.51%|245|
|fear|12.25%|16.29%|13.99%|614|
|happiness|68.42%|8.09%|14.48%|2088|
|sadness|17.10%|50.79%|25.58%|1081|
|surprise|35.08%|41.23%|37.90%|781|
|neutral|0.00%|0.00%|0.00%|1306|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|128|53|100|14|272|110|0|
|disgust|54|34|14|7|128|8|0|
|fear|104|40|100|15|208|147|0|
|happiness|367|92|326|169|1027|107|0|
|sadness|218|64|119|21|549|110|0|
|surprise|72|9|48|3|327|322|0|
|neutral|311|54|109|18|700|114|0|

## CK → Transfer

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|8.71%|16.39%|11.38%|653|
|disgust|3.41%|5.12%|4.09%|215|
|fear|11.45%|15.12%|13.03%|602|
|happiness|66.67%|7.17%|12.95%|2064|
|sadness|17.02%|50.93%|25.51%|1072|
|surprise|32.69%|38.66%|35.42%|745|
|neutral|0.00%|0.00%|0.00%|1306|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|107|53|97|14|272|110|0|
|disgust|51|11|14|3|128|8|0|
|fear|104|40|91|15|208|144|0|
|happiness|367|92|323|148|1027|107|0|
|sadness|218|64|113|21|546|110|0|
|surprise|70|9|48|3|327|288|0|
|neutral|311|54|109|18|700|114|0|

## All six directions → Transfer

|Expression|Precision|Recall|F1|Support|
|---|---:|---:|---:|---:|
|anger|17.75%|23.41%|20.19%|1354|
|disgust|9.68%|11.84%|10.65%|490|
|fear|16.70%|19.87%|18.15%|1228|
|happiness|68.09%|43.53%|53.11%|4176|
|sadness|23.47%|45.84%|31.05%|2162|
|surprise|40.43%|37.45%|38.88%|1562|
|neutral|45.75%|24.50%|31.91%|2612|

Confusion matrix with actual classes in rows and predictions in columns.

|Actual|anger|disgust|fear|happiness|sadness|surprise|neutral|
|---|---:|---:|---:|---:|---:|---:|---:|
|anger|317|130|193|120|360|147|87|
|disgust|134|58|21|38|183|10|46|
|fear|148|65|244|170|299|235|67|
|happiness|419|119|394|1818|1106|134|186|
|sadness|280|110|217|194|991|153|217|
|surprise|117|12|199|123|370|585|156|
|neutral|371|105|193|207|913|183|640|
