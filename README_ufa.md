
Для удаленного подключения через повершел

ssh -L 15432:localhost:5432 adminprofteh@85.113.58.80

или

ssh -L 5432:localhost:5432 adminprofteh@85.113.58.80

открыть пгадмин



1. 

2. 
3. python 3_modul/transcript.py --audio-dir /home/adminprofteh/projects/asr-pipeline/data/audio_preprocessing

====================================

select * from pilot.calls_raw
select * from pilot.asr_experiments

====================================

SELECT 
    cr.id AS call_id,
    cr.file_name AS audio_file,
    cr.baseline_transcript AS baseline_transcript,
    ae.hypothesis AS asr_transcript,
    ae.wer_vs_baseline,
    ae.cer_vs_baseline
FROM 
    pilot.calls_raw cr
LEFT JOIN 
    pilot.asr_experiments ae 
    ON cr.id = ae.call_id
ORDER BY cr.id;

====================================

SELECT 
    AVG(wer_vs_baseline) AS avg_wer,
    AVG(cer_vs_baseline) AS avg_cer
FROM pilot.asr_experiments
WHERE model_name = 'whisper';
