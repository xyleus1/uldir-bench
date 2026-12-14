-- Build 35662 player UI. A small visible panel carries the same observations
-- to a screen reader. All combat, targeting and movement use normal game input.
local W, H = 192, 32
local panel = CreateFrame("Frame", nil, UIParent)
panel:SetFrameStrata("TOOLTIP")
local function layout()
    local _, physicalHeight = GetPhysicalScreenSize()
    panel:SetScale(768 / (physicalHeight * UIParent:GetEffectiveScale()))
    panel:ClearAllPoints()
    panel:SetPoint("TOPLEFT", UIParent, "TOPLEFT", 0, 0)
    panel:SetSize(W * 2, H * 2)
end
layout()
local cells, colors = {}, {}
for i=0, W*H-1 do
    local t = panel:CreateTexture(nil, "OVERLAY")
    t:SetSize(2, 2)
    t:SetPoint("TOPLEFT", panel, "TOPLEFT", 2*(i%W), -2*math.floor(i/W))
    cells[i] = t
end
local function cell(i, bits)
    if colors[i] ~= bits then
        cells[i]:SetColorTexture(math.floor(bits/4), math.floor(bits/2)%2, bits%2, 1)
        colors[i] = bits
    end
end

local function json(x)
    local ty = type(x)
    if ty == "string" then
        return '"' .. x:gsub('[%z\1-\31\\"]', function(c)
            return ('\\u%04x'):format(c:byte())
        end) .. '"'
    elseif ty == "boolean" or ty == "number" then return tostring(x)
    elseif ty ~= "table" then return "null" end
    local entries = {}
    if x[1] ~= nil then
        for i,v in ipairs(x) do entries[i] = json(v) end
        return "[" .. table.concat(entries, ",") .. "]"
    end
    for k,v in pairs(x) do entries[#entries+1] = json(k) .. ":" .. json(v) end
    return "{" .. table.concat(entries, ",") .. "}"
end

local sid, head, tail, oldest, queue = "", 1, 0, 1, {}
local screenReady, loading = false, false
local movementStarts, travelYards = 0, 0
local serverSecond, tickAtSecond, calibrated
local function unixMS()
    local sec, tick = GetServerTime(), GetTime()
    if sec ~= serverSecond then
        calibrated = serverSecond ~= nil
        serverSecond, tickAtSecond = sec, tick
    end
    return sec*1000 + math.min(999, math.floor((tick-tickAtSecond)*1000))
end
local function add(kind, data)
    if sid == "" then return end
    tail = tail+1
    local entry = json({unixMS(),kind,data})
    if #entry > 1740 then entry=json({unixMS(),"overflow",{reason="one observation exceeded display capacity"}}) end
    queue[tail] = entry
    if tail-oldest >= 8192 then
        queue[oldest] = nil
        oldest = oldest + 1
        if head < oldest then head = oldest end
    end
end
local function render()
    if head > tail then return end
    -- A loading screen may hide the UI for several seconds. Hold the opening
    -- frame until the external reader has actually seen it and pressed Enter.
    if head > 1 and not screenReady then return end
    local first, entryBytes, entries = head, 0, {}
    while head <= tail and entryBytes + #queue[head] + 1 < 1840 do
        local entry = queue[head]
        entries[#entries+1] = entry
        entryBytes = entryBytes + #entry + 1
        head = head + 1
    end
    local body = "["..json(sid)..","..first..",["..table.concat(entries,",").."]]"
    local checksum, rollingChecksum = 0, 0
    for i=1,#body do
        checksum = (checksum + body:byte(i)) % 255
        rollingChecksum = (rollingChecksum + checksum) % 255
    end
    local header = string.char(math.floor(#body/256), #body%256, checksum, rollingChecksum)
    local packet = "UB8"..header..body
    for j=1,#packet do
        local v=packet:byte(j)
        local i=(j-1)*3
        cell(i, math.floor(v/32))
        cell(i+1, math.floor(v/4)%8)
        cell(i+2, (v%4)*2+1)
    end
end

local function unit(unitID)
    if not UnitExists(unitID) then return nil end
    return {name=UnitName(unitID), guid=UnitGUID(unitID), hp=UnitHealth(unitID),
        max_hp=UnitHealthMax(unitID), dead=UnitIsDeadOrGhost(unitID) and true or false}
end
local function plates(limit)
    local result={}
    for _,plate in ipairs(C_NamePlate.GetNamePlates()) do
        local token=plate.namePlateUnitToken or (plate.UnitFrame and plate.UnitFrame.unit)
        if token and UnitExists(token) and plate:IsShown() then
            local x,y=plate:GetCenter()
            local scale=plate:GetEffectiveScale()/UIParent:GetEffectiveScale()
            if x and y then result[#result+1]={UnitName(token),math.floor(100*scale*x/UIParent:GetWidth()),
                math.floor(100*(1-scale*y/UIParent:GetHeight()))} end
            if #result>=limit then break end
        end
    end
    return result
end
local function state()
    local _,clientBuild = GetBuildInfo()
    local _,_,difficulty,_,_,_,_,instanceMap = GetInstanceInfo()
    -- Native realm X points north (visual map Y). UnitPosition returns this axis first.
    local x,y,z,map = UnitPosition("player")
    local inside=IsInInstance()
    local pos = nil
    if x and y and (x~=0 or y~=0) then pos = {x=x, y=y, z=z} end
    local platesOK, visibleUnits = pcall(plates, 4)
    return {name=UnitName("player"), guid=UnitGUID("player"), build=tonumber(clientBuild),
        map=(inside or not map or map==0) and instanceMap or map, position=pos,
        sample_ms=math.floor(GetTime()*1000),
        difficulty=inside and difficulty or GetRaidDifficultyID(),
        health=UnitHealth("player"), max_health=UnitHealthMax("player"), power=UnitPower("player"),
        alive=not UnitIsDeadOrGhost("player"), in_combat=UnitAffectingCombat("player") and true or false,
        moving=GetUnitSpeed("player")>0, movement_starts=movementStarts, travel_yards=travelYards,
        facing=GetPlayerFacing(), casting=UnitCastingInfo("player"),
        interact_binding=GetBindingAction("F8", true), click_to_move=C_CVar.GetCVarBool("autoInteract"),
        target=unit("target"), units=platesOK and visibleUnits or {}, targeting=SpellIsTargeting() and true or false,
        viewport={math.floor(UIParent:GetWidth()*UIParent:GetEffectiveScale()+0.5),
            math.floor(UIParent:GetHeight()*UIParent:GetEffectiveScale()+0.5)},
        popup=StaticPopup1 and StaticPopup1:IsShown() and StaticPopup1.which or nil,
        calibrated=calibrated and true or false}
end
-- Query responses and the watermark share the ordered queue with combat events.
SLASH_ULDIRPLAYER1 = "/ubq"
SlashCmdList.ULDIRPLAYER = function(line)
    local id,op,arg=line:match("^(%x+) (%a+)%s*(.*)$")
    if not id or #id>48 then return end
    local result
    if op=="ready" then screenReady=true; return
    elseif op=="replay" and id=="0" then
        local first=arg:match("^%d+$") and tonumber(arg)
        if screenReady and first and first>=oldest and first<head then head=first end
        return
    elseif op=="barrier" then result={calibrated=calibrated and true or false}
    elseif op=="extra" then
        result={available=false}
        if ExtraActionButton1 and ExtraActionButton1:IsVisible() and ExtraActionButton1.action then
            local kind,id=GetActionInfo(ExtraActionButton1.action)
            result={available=true,kind=kind,id=id,name=kind=="spell" and GetSpellInfo(id) or nil}
        end
    elseif op=="spell" then
        local spell=tonumber(arg)
        if spell then
            local name,_,_,cast,min,max=GetSpellInfo(spell)
            local start,duration=GetSpellCooldown(spell)
            result={name=name,known=IsPlayerSpell(spell) or IsSpellKnown(spell),cast_ms=cast,
                min_range=min,max_range=max,cooldown=math.max(0,(start or 0)+(duration or 0)-GetTime())}
            if name and UnitExists("target") then
                local rangeOK, inRange = pcall(IsSpellInRange, name, "target")
                if rangeOK and inRange ~= nil then result.target_in_range = inRange == 1 end
            end
        end
    elseif op=="book" then
        local page = tonumber(arg)
        local total = 0
        for i=1,GetNumSpellTabs() do
            local _,_,first,count=GetSpellTabInfo(i)
            total=math.max(total,first+count)
        end
        local entries={}
        for i=(page-1)*8+1,math.min(total,page*8) do
            local kind,spell=GetSpellBookItemInfo(i,BOOKTYPE_SPELL)
            if kind=="SPELL" then entries[#entries+1]={id=spell,name=GetSpellBookItemName(i,BOOKTYPE_SPELL)} end
        end
        result={entries=entries,more=page*8<total}
    elseif op=="bag" then
        local bag,page=arg:match("^(%d) (%d+)$")
        bag,page=tonumber(bag),tonumber(page)
        local count=GetContainerNumSlots(bag)
        local slots={}
        for i=(page-1)*8+1,math.min(count,page*8) do
            local item=GetContainerItemID(bag,i)
            if item then slots[#slots+1]={slot=i,id=item,name=GetItemInfo(item)} end
        end
        result={slots=slots,more=page*8<count}
    elseif op=="tooltip" then
        local text={}
        if GameTooltip:IsShown() then
            for i=1,math.min(4,GameTooltip:NumLines()) do
                local label=_G["GameTooltipTextLeft"..i]
                if label and label:IsShown() then text[#text+1]=(label:GetText() or ""):sub(1,120) end
            end
        end
        result={lines=text,unit=unit("mouseover")}
    elseif op=="group" then
        result={}
        local ids=IsInRaid() and "raid" or "party"
        for j=1,GetNumGroupMembers() do
            local k=ids..j
            if UnitExists(k) then result[#result+1]={UnitName(k),UnitHealth(k),UnitHealthMax(k)} end
        end
    elseif op=="plates" then
        result=plates(12)
    elseif op=="auras" then
        result={}
        for i=1,40 do
            local name,_,count,_,_,_,_,_,_,spell=UnitAura("player",i,arg=="harmful" and "HARMFUL" or "HELPFUL")
            if not name then break end
            result[#result+1]={spell,count}
        end
    elseif op=="state" then result=state() end
    if result~=nil then add("_reply",{id=id, value=result}) end
end

local events={PLAYER_LOGIN=true, PLAYER_ENTERING_WORLD=true, PLAYER_TARGET_CHANGED=true,
    PLAYER_STARTED_MOVING=true,
    UI_SCALE_CHANGED=true, DISPLAY_SIZE_CHANGED=true, COMBAT_LOG_EVENT_UNFILTERED=true,
    LOADING_SCREEN_ENABLED=true, LOADING_SCREEN_DISABLED=true,
    CHAT_MSG_RAID=true, CHAT_MSG_RAID_LEADER=true, CHAT_MSG_PARTY=true,
    CHAT_MSG_PARTY_LEADER=true, CHAT_MSG_WHISPER=true, CHAT_MSG_WHISPER_INFORM=true, CHAT_MSG_RAID_BOSS_EMOTE=true,
    ENCOUNTER_START=true, ENCOUNTER_END=true, UI_ERROR_MESSAGE=true, PLAYER_DEAD=true, UNIT_SPELLCAST_SUCCEEDED=true}
local combat={SPELL_CAST_SUCCESS="cast_done", SPELL_CAST_START="cast_start", SPELL_CAST_FAILED="cast_failed",
    SPELL_DAMAGE="damage", RANGE_DAMAGE="damage", SWING_DAMAGE="damage", SPELL_HEAL="heal",
    SPELL_AURA_APPLIED="aura_added", SPELL_AURA_REMOVED="aura_removed",UNIT_DIED="death"}
for e in pairs(events) do panel:RegisterEvent(e) end
panel:SetScript("OnEvent",function(_,e,...)
    if e=="PLAYER_LOGIN" then
        sid=("%s-%s-%d-%d"):format(UnitGUID("player") or "player", GetServerTime(),math.floor(GetTime()*1000),math.random(1000000))
        if not InCombatLockdown() then SetBinding("F8","INTERACTTARGET") end
        add("_state",state())
    elseif e=="LOADING_SCREEN_ENABLED" then loading=true
    elseif e=="LOADING_SCREEN_DISABLED" then loading=false; layout()
    elseif e=="PLAYER_STARTED_MOVING" then movementStarts=movementStarts+1
    elseif e=="UI_SCALE_CHANGED" or e=="DISPLAY_SIZE_CHANGED" then layout()
    elseif e=="COMBAT_LOG_EVENT_UNFILTERED" then
        local _,sub,_,src,sname,_,_,dst,dname,_,_,a,b,_,d=CombatLogGetCurrentEventInfo()
        local kind=combat[sub]
        if kind and (src==UnitGUID("player") or dst==UnitGUID("player")) then
            add(kind,{source_guid=src, source_name=sname, target_guid=dst, target_name=dname,
                spell_id=sub~="SWING_DAMAGE" and sub~="UNIT_DIED" and a or nil,
                name=type(b)=="string" and b or nil, amount=sub=="SWING_DAMAGE" and a or type(d)=="number" and d or nil})
        end
    elseif e=="UNIT_SPELLCAST_SUCCEEDED" then
        local token,cast,spell=...
        if token=="player" then add("spell_cast",{source_guid=UnitGUID("player"),spell_id=spell,cast_guid=cast}) end
    elseif e=="CHAT_MSG_RAID_BOSS_EMOTE" then add("boss_emote",{text=(...)})
    elseif e=="CHAT_MSG_WHISPER_INFORM" then local msg,to=...; add("chat",{channel=e,from=UnitName("player"),to=to,text=msg})
    elseif e:match("^CHAT_MSG_") then local msg,from=...; add("chat",{channel=e,from=from,text=msg})
    elseif e=="ENCOUNTER_START" or e=="ENCOUNTER_END" then local id,name,_,_,success=...
        add("encounter",{phase=e,name=name,id=id,success=success})
    elseif e=="PLAYER_DEAD" then add("death",{target=UnitGUID("player")})
    elseif e=="PLAYER_TARGET_CHANGED" then add("target_changed",unit("target") or {})
    elseif e=="UI_ERROR_MESSAGE" then local _,msg=...; add("action_error",{text=msg})
    elseif e=="PLAYER_ENTERING_WORLD" then add("_state",state()) end
end)
local lastState,lastDraw,lastMove,previous=0,0,0,nil
panel:SetScript("OnUpdate",function(_, elapsed)
    unixMS() -- calibrate the server-second boundary even if the player is idle
    if loading then return end
    travelYards=travelYards+GetUnitSpeed("player")*(elapsed or 0)
    local clock=GetTime()
    if clock-lastState>=0.30 then
        lastState=clock
        local current=state()
        add("_state",current)
        if previous and (previous.map~=current.map or previous.moving~=current.moving or
            (current.moving and clock-lastMove>=1)) then
            lastMove=clock
            add("movement",{map=current.map,moving=current.moving,position=current.position,facing=current.facing})
        end
        previous=current
    end
    if clock-lastDraw>=0.09 then lastDraw=clock; render() end
end)
