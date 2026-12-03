* Encoding: UTF-8.
***RECODE & COMPUTE SYNTAX FOR CREATING OUTCOME VARIABLES***

RECODE PSS10_4 PSS10_5 PSS10_7 PSS10_8 (0=4) (1=3) (2=2) (3=1) (4=0) INTO PSS10_4R PSS10_5R 
    PSS10_7R PSS10_8R.
EXECUTE.

COMPUTE PSSTotal=sum(PSS10_1,PSS10_2,PSS10_3,PSS10_4R,PSS10_5R,PSS10_6,PSS10_7R,PSS10_8R,PSS10_9,
    PSS10_10).
EXECUTE.

COMPUTE GADTotal=sum(GAD7_1,GAD7_2,GAD7_3,GAD7_4,GAD7_5,GAD7_6,GAD7_7).
EXECUTE.

COMPUTE PHQTotal=sum(PHQ8_1,PHQ8_2,PHQ8_3,PHQ8_4,PHQ8_5,PHQ8_6,PHQ8_7,PHQ8_8).
EXECUTE.

***ANCOVA ANALYSES SYNTAX***

UNIANOVA PSSTotal BY Sample WITH Age Firstgen Hetero Woman Anothergender Indigenous Asian Black 
    Multiracial Otherrace
  /METHOD=SSTYPE(3)
  /INTERCEPT=INCLUDE
  /PLOT=PROFILE(Sample) TYPE=LINE ERRORBAR=NO MEANREFERENCE=NO YAXIS=AUTO
  /EMMEANS=TABLES(Sample) WITH(Age=MEAN Firstgen=MEAN Hetero=MEAN Woman=MEAN Anothergender=MEAN 
    Indigenous=MEAN Asian=MEAN Black=MEAN Multiracial=MEAN Otherrace=MEAN) COMPARE ADJ(LSD)
  /PRINT ETASQ DESCRIPTIVE
  /CRITERIA=ALPHA(.05)
  /DESIGN=Age Firstgen Hetero Woman Anothergender Indigenous Asian Black Multiracial Otherrace 
    Sample.

UNIANOVA GADTotal BY Sample WITH Age Firstgen Hetero Woman Anothergender Indigenous Asian Black 
    Multiracial Otherrace Latinx
  /METHOD=SSTYPE(3)
  /INTERCEPT=INCLUDE
  /PLOT=PROFILE(Sample) TYPE=LINE ERRORBAR=NO MEANREFERENCE=NO YAXIS=AUTO
  /EMMEANS=TABLES(Sample) WITH(Age=MEAN Firstgen=MEAN Hetero=MEAN Woman=MEAN Anothergender=MEAN 
    Indigenous=MEAN Asian=MEAN Black=MEAN Multiracial=MEAN Otherrace=MEAN Latinx=MEAN) COMPARE ADJ(LSD)
  /PRINT ETASQ DESCRIPTIVE
  /CRITERIA=ALPHA(.05)
  /DESIGN=Age Firstgen Hetero Woman Anothergender Indigenous Asian Black Multiracial Otherrace 
    Latinx Sample.

UNIANOVA PHQTotal BY Sample WITH Age Firstgen Hetero Woman Anothergender Indigenous Asian Black 
    Multiracial Otherrace Latinx
  /METHOD=SSTYPE(3)
  /INTERCEPT=INCLUDE
  /PLOT=PROFILE(Sample) TYPE=LINE ERRORBAR=NO MEANREFERENCE=NO YAXIS=AUTO
  /EMMEANS=TABLES(Sample) WITH(Age=MEAN Firstgen=MEAN Hetero=MEAN Woman=MEAN Anothergender=MEAN 
    Indigenous=MEAN Asian=MEAN Black=MEAN Multiracial=MEAN Otherrace=MEAN Latinx=MEAN) COMPARE ADJ(LSD)
  /PRINT ETASQ DESCRIPTIVE
  /CRITERIA=ALPHA(.05)
  /DESIGN=Age Firstgen Hetero Woman Anothergender Indigenous Asian Black Multiracial Otherrace 
    Latinx Sample.
