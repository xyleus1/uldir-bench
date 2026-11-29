-- Run on a private staging copy of bfa_world after assigning both session
-- variables to confirmed Uldir gameobject spawn GUIDs. Missing either is a no-op.
START TRANSACTION;
SELECT guid, id, map, position_x, position_y, position_z, ScriptName
FROM gameobject
WHERE guid IN (@left_guid, @right_guid)
FOR UPDATE;

SELECT COUNT(*) INTO @usable
FROM gameobject
WHERE map = 1861 AND guid IN (@left_guid, @right_guid)
  AND COALESCE(ScriptName, '') IN ('', 'go_uldir_matrix_left', 'go_uldir_matrix_right');

SELECT COUNT(*) INTO @other_bindings
FROM gameobject
WHERE map = 1861 AND guid NOT IN (@left_guid, @right_guid)
  AND ScriptName IN ('go_uldir_matrix_left', 'go_uldir_matrix_right');

UPDATE gameobject
SET ScriptName = IF(guid = @left_guid, 'go_uldir_matrix_left', 'go_uldir_matrix_right')
WHERE @usable = 2 AND @other_bindings = 0 AND @left_guid <> @right_guid
  AND guid IN (@left_guid, @right_guid) AND map = 1861;
SELECT @usable AS verified_rows_required_two, @other_bindings AS conflicting_rows_required_zero;
COMMIT;
