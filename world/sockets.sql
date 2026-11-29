-- HavenCore Databases2. Facing the machine from the two Matrix pickups (+X),
-- Socket001 ends the left (+Y) route. Socket002 ends the right (-Y) route.
START TRANSACTION;
SELECT COUNT(*) INTO @usable
FROM gameobject AS g
JOIN gameobject_template AS t ON t.entry = g.id
JOIN creature AS drive ON drive.guid = 210456379 AND drive.id = 136263 AND drive.map = g.map
JOIN creature_template AS dt ON dt.entry = drive.id
WHERE g.map = 1861 AND FIND_IN_SET('16', g.spawnDifficulties)
  AND FIND_IN_SET('16', drive.spawnDifficulties) AND dt.ScriptName = 'npc_reorigination_drive'
  AND POW(g.position_x-drive.position_x,2) + POW(g.position_y-drive.position_y,2)
    + POW(g.position_z-drive.position_z,2) <= 150*150
  AND ((g.guid = 210414501 AND g.id = 291253 AND t.name = 'Doodad_8du_nazmirraid_Socket001'
       AND g.position_y > drive.position_y AND COALESCE(g.ScriptName,'') IN ('','go_uldir_matrix_left'))
    OR (g.guid = 210414502 AND g.id = 291252 AND t.name = 'Doodad_8du_nazmirraid_Socket002'
       AND g.position_y < drive.position_y AND COALESCE(g.ScriptName,'') IN ('','go_uldir_matrix_right')));

SELECT COUNT(*) INTO @conflicts
FROM gameobject
WHERE map = 1861 AND guid NOT IN (210414501,210414502)
  AND ScriptName IN ('go_uldir_matrix_left','go_uldir_matrix_right');

-- Fifteen unpooled pickups were recorded at two points in the supplied world.
-- HavenCore enables every such creature together. Keep one of each on Mythic.
SELECT COUNT(*) = 15
    AND SUM(guid IN (210456157,210456172,210456184,210456234,210456246,210456251,210456260,210456327,210456341,210456346)
            AND ABS(position_x-449.295)<0.01 AND ABS(position_y+148.024)<0.01 AND ABS(position_z-475.121)<0.01) = 10
    AND SUM(guid IN (210456162,210456239,210456259,210456334,210456353)
            AND ABS(position_x-449.233)<0.01 AND ABS(position_y+364.332)<0.01 AND ABS(position_z-475.059)<0.01) = 5
    AND SUM(PhaseId=0 AND PhaseGroup=0 AND phaseUseFlags=0
            AND spawnDifficulties IN ('14,15,16,17','14,15,17')) = 15
    AND SUM(guid IN (210456157,210456162) AND spawnDifficulties='14,15,16,17') = 2
INTO @pickups FROM creature WHERE map=1861 AND id=134107;

UPDATE gameobject
SET ScriptName = IF(guid = 210414501, 'go_uldir_matrix_left', 'go_uldir_matrix_right')
WHERE @usable = 2 AND @conflicts = 0 AND @pickups AND guid IN (210414501,210414502);
UPDATE creature SET spawnDifficulties='14,15,17'
WHERE @usable = 2 AND @conflicts = 0 AND @pickups AND map=1861 AND id=134107
  AND guid NOT IN (210456157,210456162) AND spawnDifficulties='14,15,16,17';
SELECT @usable = 2 AND @conflicts = 0 AND @pickups AND COUNT(*) = 2
  AND (SELECT COUNT(*) FROM creature WHERE map=1861 AND id=134107 AND FIND_IN_SET('16',spawnDifficulties)) = 2
FROM gameobject
WHERE (guid = 210414501 AND ScriptName = 'go_uldir_matrix_left')
   OR (guid = 210414502 AND ScriptName = 'go_uldir_matrix_right');
COMMIT;
