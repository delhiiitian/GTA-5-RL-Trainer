using System;
using System.Collections.Generic;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using GTA;
using GTA.Math;
using GTA.Native;

public class RLTelemetry : Script
{
    private UdpClient udpClient;
    private readonly string host = "127.0.0.1";
    private readonly int port = 5556;
    private readonly HashSet<int> damagedPedIds = new HashSet<int>();
    private readonly HashSet<int> killedPedIds = new HashSet<int>();
    private readonly HashSet<int> damagedVehIds = new HashSet<int>();
    private int totalPedsHit = 0;
    private int totalKills = 0;
    private int totalVehsHit = 0;
    private int idleTicks = 0;
    private int consecutiveErrors = 0;
    private int totalScriptErrors = 0;
    private int scriptRecoveries = 0;
    private double lastTickMs = 0.0;
    private readonly DateTime scriptStartedAt = DateTime.UtcNow;

    // --- RL command channel (Python server -> this script), UDP 5557: "fire=1;wanted=3" ---
    private UdpClient cmdClient;
    private const int CommandPort = 5557;
    private bool pendingFire = false;
    private DateTime lastLoadoutAt = DateTime.MinValue;
    private readonly HashSet<int> damagedCopIds = new HashSet<int>();
    private readonly HashSet<int> killedCopIds = new HashSet<int>();
    private int totalCopsHit = 0;
    private int totalCopsKilled = 0;
    private readonly Dictionary<int, int> lastPedHealth = new Dictionary<int, int>();
    private int totalDamageDealt = 0;
    private int totalHitEvents = 0;
    private int totalVehHitEvents = 0;   // every time a vehicle LOSES health while we are its last damager (shots, punches; not our own car)
    private int totalVehDamageDealt = 0;  // body + engine health those vehicles lost
    private readonly Dictionary<int, float> vehHealthPrev = new Dictionary<int, float>();
    private readonly HashSet<int> deadSeenIds = new HashSet<int>();
    private int totalDeadSeen = 0;
    private DateTime lastAggressionAt = DateTime.MinValue;
    private const uint PistolHash = 0x1B06D571;
    private const uint SmgHash = 0x2BE6766B;
    private const uint UnarmedHash = 0xA2719263;

    // Native hashes taken from ScriptHookV SDK natives.h (numeric, so they work whatever names your
    // ScriptHookVDotNet version uses). tests/test_telemetry_natives.py re-checks every value against natives.h.
    private const Hash N_CLEAR_PED_LAST_DAMAGE_BONE = (Hash)0x8EF6B7AC68E2F01B;
    private const Hash N_GET_AMMO_IN_PED_WEAPON = (Hash)0x015A522136D7F951;
    private const Hash N_GET_CLOCK_HOURS = (Hash)0x25223CA6B4D20B7F;
    private const Hash N_GET_ENTITY_HEIGHT_ABOVE_GROUND = (Hash)0x1DD55701034110E5;
    private const Hash N_GET_ENTITY_MAX_HEALTH = (Hash)0x15D757606D170C3C;
    private const Hash N_GET_ENTITY_MODEL = (Hash)0x9F47B058362C84B5;
    private const Hash N_GET_ENTITY_PITCH = (Hash)0xD45DC2893621E1FE;
    private const Hash N_GET_ENTITY_ROLL = (Hash)0x831E0242595560DF;
    private const Hash N_GET_ENTITY_SPEED = (Hash)0xD5037BA82E12416F;
    private const Hash N_GET_ENTITY_SPEED_VECTOR = (Hash)0x9A8D700A51CB7B0D;
    private const Hash N_CAST_RAY_POINT_TO_POINT = (Hash)0x377906D8A31E5586;
    private const Hash N_GET_RAYCAST_RESULT = (Hash)0x3D87450E15D98694;
    private const Hash N_GET_NAME_OF_ZONE = (Hash)0xCD90657D4C30E1CA;
    private const Hash N_GET_PED_ARMOUR = (Hash)0x9483AF821605B1D8;
    private const Hash N_GET_PED_KILLER = (Hash)0x93C8B64DEB84728C;
    private const Hash N_GET_PED_LAST_DAMAGE_BONE = (Hash)0xD75960F6BD9EA49C;
    private const Hash N_GET_PED_RELATIONSHIP_GROUP_HASH = (Hash)0x7DBDD04862D95F04;
    private const Hash N_GET_PED_TYPE = (Hash)0xFF059E1E4C01E63C;
    private const Hash N_GET_PLAYER_WANTED_CENTRE_POSITION = (Hash)0x0C92BA89F1AF26F8;
    private const Hash N_GET_SELECTED_PED_WEAPON = (Hash)0x0A6DB4965674D243;
    private const Hash N_GET_VEHICLE_CLASS = (Hash)0x29439776AAA00A62;
    private const Hash N_GIVE_WEAPON_TO_PED = (Hash)0xBF0FD6E56C964FCB;
    private const Hash N_CLEAR_ENTITY_LAST_DAMAGE_ENTITY = (Hash)0xA72CD9CA74A5ECBA;
    private const Hash N_HAS_ENTITY_BEEN_DAMAGED_BY_ENTITY = (Hash)0xC86D67D52A707CF8;
    private const Hash N_HAS_ENTITY_CLEAR_LOS_TO_ENTITY = (Hash)0xFCDFF7B72D23A1AC;
    private const Hash N_HAS_PED_GOT_WEAPON = (Hash)0x8DECB02F88F428BC;
    private const Hash N_IS_ENTITY_IN_AIR = (Hash)0x886E37EC497200B6;
    private const Hash N_IS_ENTITY_ON_FIRE = (Hash)0x28D3FED7190D3A0B;
    private const Hash N_IS_ENTITY_UPSIDEDOWN = (Hash)0x1DBD58820FA61D71;
    private const Hash N_IS_PED_ARMED = (Hash)0x475768A975D5AD17;
    private const Hash N_IS_PED_DEAD_OR_DYING = (Hash)0x3317DEDB88C95038;
    private const Hash N_IS_PED_FALLING = (Hash)0xFB92A102F1C4DFA3;
    private const Hash N_IS_PED_IN_ANY_HELI = (Hash)0x298B91AE825E5705;
    private const Hash N_IS_PED_IN_ANY_PLANE = (Hash)0x5FFF4CFC74D8FB80;
    private const Hash N_IS_PED_IN_ANY_POLICE_VEHICLE = (Hash)0x0BD04E29640C9C12;
    private const Hash N_IS_PED_IN_COMBAT = (Hash)0x4859F1FC66A6278E;
    private const Hash N_IS_PED_IN_COVER = (Hash)0x60DFD0691A170B88;
    private const Hash N_IS_PED_IN_MELEE_COMBAT = (Hash)0x4E209B2C1EAD5159;
    private const Hash N_IS_PED_JUMPING = (Hash)0xCEDABC5900A0BF97;
    private const Hash N_IS_PED_RAGDOLL = (Hash)0x47E4E977581C5B55;
    private const Hash N_IS_PED_RELOADING = (Hash)0x24B100C68C645951;
    private const Hash N_IS_PED_RUNNING = (Hash)0xC5286FFC176F28A2;
    private const Hash N_IS_PED_SHOOTING = (Hash)0x34616828CD07F1A1;
    private const Hash N_IS_PED_SPRINTING = (Hash)0x57E457CD2C0FC168;
    private const Hash N_IS_PLAYER_BEING_ARRESTED = (Hash)0x388A47C51ABDAC8E;
    private const Hash N_IS_PLAYER_FREE_AIMING = (Hash)0x2E397FD2ECD37C87;
    private const Hash N_IS_VEHICLE_ON_ALL_WHEELS = (Hash)0xB104CD1BABF302E2;
    private const Hash N_IS_VEHICLE_SIREN_ON = (Hash)0x4C9BF537BE2634B2;
    private const Hash N_IS_VEHICLE_STUCK_ON_ROOF = (Hash)0xB497F06B288DCFDF;
    private const Hash N_SET_CURRENT_PED_WEAPON = (Hash)0xADF692B254977C0C;
    private const Hash N_SET_PED_INFINITE_AMMO = (Hash)0x3EDCB0505123623B;
    private const Hash N_SET_PED_INFINITE_AMMO_CLIP = (Hash)0x183DADC6AA953186;
    private const Hash N_SET_PED_SHOOTS_AT_COORD = (Hash)0x96A05E4FB321B1BA;
    private const Hash N_SET_PLAYER_WANTED_LEVEL = (Hash)0x39FF19C64EF7DA5B;
    private const Hash N_SET_PLAYER_WANTED_LEVEL_NOW = (Hash)0xE0A7D1E497FFCD6F;

    public RLTelemetry()
    {
        try
        {
            cmdClient = new UdpClient(CommandPort);
        }
        catch
        {
            cmdClient = null;
        }
        udpClient = new UdpClient();
        Interval = 33; // 30 Hz telemetry
        Tick += OnTick;
        Aborted += OnAborted;
    }

    // Called after repeated failures: rebuild the sockets and drop every cache. The script keeps running
    // instead of staying broken (a stuck script looks exactly like a trainer bug from the outside).
    private void SoftRecover()
    {
        scriptRecoveries++;
        try
        {
            udpClient.Dispose();
        }
        catch
        {
        }
        try
        {
            udpClient = new UdpClient();
        }
        catch
        {
        }
        try
        {
            if (cmdClient != null)
                cmdClient.Close();
        }
        catch
        {
        }
        try
        {
            cmdClient = new UdpClient(CommandPort);
        }
        catch
        {
            cmdClient = null;
        }
        damagedPedIds.Clear();
        killedPedIds.Clear();
        damagedVehIds.Clear();
        damagedCopIds.Clear();
        killedCopIds.Clear();
        lastPedHealth.Clear();
        headHitPedIds.Clear();
        headshotPedIds.Clear();
        deadSeenIds.Clear();
        richSlowCache = "";
        extraCache = "";
        pendingFire = false;
    }

    private void OnAborted(object sender, EventArgs e)
    {
        udpClient.Dispose();
        if (cmdClient != null)
            cmdClient.Close();
    }

    private static bool IsCopPed(Ped p)
    {
        try
        {
            int t = Function.Call<int>(N_GET_PED_TYPE, p);
            if (t == 6 || t == 27 || t == 29) // COP, SWAT, ARMY
                return true;
            // Fallback: the "COP" relationship group (joaat("COP") = 0xA49E591C)
            uint g = Function.Call<uint>(N_GET_PED_RELATIONSHIP_GROUP_HASH, p);
            return g == 0xA49E591C;
        }
        catch
        {
            return false;
        }
    }

    private void HandleCommand(string msg)
    {
        string[] parts = msg.Split(';');
        for (int i = 0; i < parts.Length; i++)
        {
            string[] kv = parts[i].Split('=');
            if (kv.Length != 2)
                continue;
            int val;
            if (!int.TryParse(kv[1], out val))
                continue;
            if (kv[0] == "fire")
            {
                pendingFire = val != 0;
            }
            else if (kv[0] == "wanted")
            {
                try
                {
                    int lvl = Math.Max(0, Math.Min(5, val));
                    Function.Call(N_SET_PLAYER_WANTED_LEVEL, Game.Player, lvl, false);
                    Function.Call(N_SET_PLAYER_WANTED_LEVEL_NOW, Game.Player, false);
                }
                catch
                {
                }
            }
        }
    }

    private void PumpCommands()
    {
        if (cmdClient == null)
            return;
        try
        {
            int guard = 0;
            while (cmdClient.Available > 0 && guard++ < 16)
            {
                IPEndPoint ep = null;
                byte[] data = cmdClient.Receive(ref ep);
                HandleCommand(Encoding.ASCII.GetString(data));
            }
        }
        catch
        {
        }
    }

    // Gives the player a pistol + SMG with infinite clips (so the agent never has to reload / manage ammo).
    private void EnsureLoadout(Ped player)
    {
        DateTime now = DateTime.UtcNow;
        if ((now - lastLoadoutAt).TotalSeconds < 3.0)
            return;
        lastLoadoutAt = now;
        try
        {
            if (!Function.Call<bool>(N_HAS_PED_GOT_WEAPON, player, PistolHash, false))
                Function.Call(N_GIVE_WEAPON_TO_PED, player, PistolHash, 9999, false, false);
            if (!Function.Call<bool>(N_HAS_PED_GOT_WEAPON, player, SmgHash, false))
                Function.Call(N_GIVE_WEAPON_TO_PED, player, SmgHash, 9999, false, false);
            Function.Call(N_SET_PED_INFINITE_AMMO_CLIP, player, true);
            Function.Call(N_SET_PED_INFINITE_AMMO, player, true, PistolHash);
            Function.Call(N_SET_PED_INFINITE_AMMO, player, true, SmgHash);
        }
        catch
        {
        }
    }

    // Best auto-aim target: nearest living ped in front of the camera with clear line of sight within 45 m.
    // Police are preferred while the player is wanted. Returns null if nothing valid.
    private Ped FindFireTarget(Ped player, int wantedLevel, out double dist)
    {
        dist = -1.0;
        Ped best = null;
        double bestScore = double.MaxValue;
        try
        {
            Ped[] peds = World.GetNearbyPeds(player, 45.0f);
            if (peds == null)
                return null;
            Vector3 p = player.Position;
            foreach (Ped ped in peds)
            {
                if (ped == null || !ped.Exists() || ped == player || ped.IsDead)
                    continue;
                if (Math.Abs(SignedTurnDegrees(player, ped.Position)) > 85.0)
                    continue;
                if (!Function.Call<bool>(N_HAS_ENTITY_CLEAR_LOS_TO_ENTITY, player, ped, 17))
                    continue;
                double dx = ped.Position.X - p.X;
                double dy = ped.Position.Y - p.Y;
                double d = Math.Sqrt(dx * dx + dy * dy);
                double score = d;
                if (wantedLevel > 0 && IsCopPed(ped))
                    score -= 1000.0;
                if (score < bestScore)
                {
                    bestScore = score;
                    best = ped;
                    dist = d;
                }
            }
        }
        catch
        {
            return null;
        }
        return best;
    }

    private void ScanCops(Ped player, out int copsNearby, out double nearestCopDist, out double nearestCopAngle)
    {
        copsNearby = 0;
        nearestCopDist = -1.0;
        nearestCopAngle = 0.0;
        try
        {
            Ped[] peds = World.GetNearbyPeds(player, 80.0f);
            if (peds == null)
                return;
            Vector3 p = player.Position;
            double bestSq = double.MaxValue;
            Ped bestCop = null;
            foreach (Ped ped in peds)
            {
                if (ped == null || !ped.Exists() || ped == player || ped.IsDead || !IsCopPed(ped))
                    continue;
                copsNearby++;
                double dx = ped.Position.X - p.X;
                double dy = ped.Position.Y - p.Y;
                double dsq = dx * dx + dy * dy;
                if (dsq < bestSq)
                {
                    bestSq = dsq;
                    bestCop = ped;
                }
            }
            if (bestCop != null)
            {
                nearestCopDist = FiniteOrZero(Math.Sqrt(bestSq));
                nearestCopAngle = SignedTurnDegrees(player, bestCop.Position);
            }
        }
        catch
        {
        }
    }

    // =====================================================================================================
    // Rich telemetry: everything the trainer can use to reward or punish the agent.
    // All natives are called through N_* numeric hashes (see tests/test_telemetry_natives.py).
    // Every call is wrapped so one failing native can never break the whole packet.
    // =====================================================================================================
    private int richTick = 0;
    private string richSlowCache = "";
    private int shotsFired = 0;
    private bool wasShooting = false;
    private int headshotKills = 0;
    private readonly HashSet<int> headshotPedIds = new HashSet<int>();
    private const int HeadBone = 31086; // SKEL_Head (0x796E)
    private const int NeckBone = 39317; // SKEL_Neck_1 (0x9995)
    // ---- body-part scoring: skeleton bone -> region (generated from ScriptHookV SDK enums.h)
    // region ids: 1 head, 2 neck, 3 torso (spine / pelvis / shoulders), 4 arms (incl. hands), 5 legs (incl. feet)
    private static readonly Dictionary<int, int> BoneRegion = BuildBoneRegions();
    private readonly int[] hitsByRegion = new int[6];
    private int lastHitBone = 0;
    private int lastHitRegion = 0;

    private static Dictionary<int, int> BuildBoneRegions()
    {
        Dictionary<int, int> m = new Dictionary<int, int>();
        int[] head = { 0x796e };
        int[] neck = { 0x8b93, 0x9995 };
        int[] torso = { 0x29d2, 0x2e28, 0x5c01, 0x60f0, 0x60f1, 0x60f2, 0xe0fd, 0xfcd9 };
        int[] arms = { 0x1029, 0x102a, 0x1039, 0x103a, 0x1049, 0x104a, 0x1059, 0x105a, 0x1470, 0x49d9, 0x67f2, 0x67f3, 0x67f4, 0x67f5, 0x67f6, 0x6e5c, 0x90ff, 0x9d4d, 0xab22, 0xb1c5, 0xdead, 0xe5f2, 0xe5f3, 0xe5f4, 0xe5f5, 0xe5f6, 0xee4f, 0xeeeb, 0xfa10, 0xfa11, 0xfa40, 0xfa41, 0xfa50, 0xfa51, 0xfa60, 0xfa61, 0xfa70, 0xfa71, 0xff9, 0xffa };
        int[] legs = { 0x192a, 0x3779, 0x512d, 0x5c57, 0x83c, 0x9000, 0xca72, 0xcc4d, 0xe39f, 0xf9bb };
        foreach (int b in head) m[b] = 1;
        foreach (int b in neck) m[b] = 2;
        foreach (int b in torso) m[b] = 3;
        foreach (int b in arms) m[b] = 4;
        foreach (int b in legs) m[b] = 5;
        return m;
    }

    private void RecordBodyHit(int pedHandle, int bone)
    {
        int region;
        if (!BoneRegion.TryGetValue(bone, out region))
            region = 0;
        hitsByRegion[region]++;
        lastHitBone = bone;
        lastHitRegion = region;
        if (region == 1 || region == 2)
        {
            headshotHits++;
            headHitPedIds.Add(pedHandle);
        }
    }

    private int headshotHits = 0; // every damaging hit that landed on the head / neck
    private readonly HashSet<int> headHitPedIds = new HashSet<int>();

    private static string JB(string key, bool v)
    {
        return ",\"" + key + "\":" + (v ? "true" : "false");
    }

    private static string JI(string key, long v)
    {
        return ",\"" + key + "\":" + v.ToString(CultureInfo.InvariantCulture);
    }

    private static string JF(string key, double v, string fmt)
    {
        return ",\"" + key + "\":" + FiniteOrZero(v).ToString(fmt, CultureInfo.InvariantCulture);
    }

    private static string JS(string key, string v)
    {
        string safe = (v == null ? "" : v).Replace("\\", "/").Replace("\"", "'");
        return ",\"" + key + "\":\"" + safe + "\"";
    }

    private static bool NB(Hash h, params InputArgument[] a)
    {
        try
        {
            return Function.Call<bool>(h, a);
        }
        catch
        {
            return false;
        }
    }

    private static double NF(Hash h, params InputArgument[] a)
    {
        try
        {
            return FiniteOrZero(Function.Call<float>(h, a));
        }
        catch
        {
            return 0.0;
        }
    }

    private static long NU(Hash h, params InputArgument[] a)
    {
        try
        {
            return (long)Function.Call<uint>(h, a);
        }
        catch
        {
            return 0;
        }
    }

    private static int NI(Hash h, params InputArgument[] a)
    {
        try
        {
            return Function.Call<int>(h, a);
        }
        catch
        {
            return 0;
        }
    }

    private string BuildRichJson(Ped player, Vehicle car, bool inVehicle, int wantedLevel)
    {
        StringBuilder sb = new StringBuilder(1400);
        Vector3 pos = player.Position;

        // ---- player state (cheap, every tick)
        sb.Append(JI("player_armor", NI(N_GET_PED_ARMOUR, player)));
        sb.Append(JI("player_max_health", NI(N_GET_ENTITY_MAX_HEALTH, player)));
        sb.Append(JF("ped_speed", NF(N_GET_ENTITY_SPEED, player), "F2"));
        sb.Append(JF("pos_z", pos.Z, "F2"));
        sb.Append(JF("player_heading", player.Heading, "F1"));
        sb.Append(JF("height_above_ground", NF(N_GET_ENTITY_HEIGHT_ABOVE_GROUND, player), "F1"));
        sb.Append(JB("is_ragdoll", NB(N_IS_PED_RAGDOLL, player)));
        sb.Append(JB("is_falling", NB(N_IS_PED_FALLING, player)));
        sb.Append(JB("is_jumping", NB(N_IS_PED_JUMPING, player)));
        sb.Append(JB("is_sprinting", NB(N_IS_PED_SPRINTING, player)));
        sb.Append(JB("is_running", NB(N_IS_PED_RUNNING, player)));
        sb.Append(JB("is_in_cover", NB(N_IS_PED_IN_COVER, player, false)));
        sb.Append(JB("is_free_aiming", NB(N_IS_PLAYER_FREE_AIMING, Game.Player)));
        sb.Append(JB("is_reloading", NB(N_IS_PED_RELOADING, player)));
        sb.Append(JB("on_fire", NB(N_IS_ENTITY_ON_FIRE, player)));
        sb.Append(JB("is_armed", NB(N_IS_PED_ARMED, player, 7)));
        sb.Append(JB("is_busted", NB(N_IS_PLAYER_BEING_ARRESTED, Game.Player, true)));
        sb.Append(JB("in_police_vehicle", NB(N_IS_PED_IN_ANY_POLICE_VEHICLE, player)));

        // ---- weapon, shots and headshots
        uint weapon = 0;
        try
        {
            weapon = Function.Call<uint>(N_GET_SELECTED_PED_WEAPON, player);
        }
        catch
        {
        }
        sb.Append(JI("weapon_hash", weapon));
        sb.Append(JI("weapon_ammo", NI(N_GET_AMMO_IN_PED_WEAPON, player, weapon)));
        bool shootingNow = NB(N_IS_PED_SHOOTING, player);
        if (shootingNow && !wasShooting)
            shotsFired++;
        wasShooting = shootingNow;
        sb.Append(JI("shots_fired", shotsFired));
        sb.Append(JI("headshot_kills", headshotKills));
        sb.Append(JI("headshot_hits", headshotHits));
        sb.Append(JI("hits_head", hitsByRegion[1]));
        sb.Append(JI("hits_neck", hitsByRegion[2]));
        sb.Append(JI("hits_torso", hitsByRegion[3]));
        sb.Append(JI("hits_arms", hitsByRegion[4]));
        sb.Append(JI("hits_legs", hitsByRegion[5]));
        sb.Append(JI("hits_other", hitsByRegion[0]));
        sb.Append(JI("last_hit_bone", lastHitBone));
        sb.Append(JI("last_hit_region", lastHitRegion));

        // ---- distance to the police search area (flee it to lose the stars)
        double wantedCenterDist = -1.0;
        if (wantedLevel > 0)
        {
            try
            {
                Vector3 wc = Function.Call<Vector3>(N_GET_PLAYER_WANTED_CENTRE_POSITION, Game.Player);
                double wdx = wc.X - pos.X;
                double wdy = wc.Y - pos.Y;
                wantedCenterDist = Math.Sqrt(wdx * wdx + wdy * wdy);
            }
            catch
            {
                wantedCenterDist = -1.0;
            }
        }
        sb.Append(JF("wanted_center_dist", wantedCenterDist, "F1"));

        // ---- vehicle state (only meaningful while driving)
        int vehClass = -1;
        bool isAircraft = false;
        if (inVehicle && car != null && car.Exists())
        {
            vehClass = NI(N_GET_VEHICLE_CLASS, car);
            bool heli = NB(N_IS_PED_IN_ANY_HELI, player);
            bool plane = NB(N_IS_PED_IN_ANY_PLANE, player);
            isAircraft = heli || plane || vehClass == 15 || vehClass == 16;
            sb.Append(JI("veh_class", vehClass));
            sb.Append(JI("veh_model", NU(N_GET_ENTITY_MODEL, car)));
            sb.Append(JB("in_heli", heli));
            sb.Append(JB("in_plane", plane));
            sb.Append(JF("veh_roll", NF(N_GET_ENTITY_ROLL, car), "F1"));
            sb.Append(JF("veh_pitch", NF(N_GET_ENTITY_PITCH, car), "F1"));
            sb.Append(JB("veh_upside_down", NB(N_IS_ENTITY_UPSIDEDOWN, car)));
            sb.Append(JB("veh_on_all_wheels", NB(N_IS_VEHICLE_ON_ALL_WHEELS, car)));
            sb.Append(JB("veh_stuck_on_roof", NB(N_IS_VEHICLE_STUCK_ON_ROOF, car)));
            sb.Append(JB("veh_in_air", NB(N_IS_ENTITY_IN_AIR, car)));
            sb.Append(JB("veh_on_fire", NB(N_IS_ENTITY_ON_FIRE, car)));
            sb.Append(JB("veh_siren_on", NB(N_IS_VEHICLE_SIREN_ON, car)));
            sb.Append(JF("veh_height_above_ground", NF(N_GET_ENTITY_HEIGHT_ABOVE_GROUND, car), "F1"));
            try
            {
                // relative speed vector: X = sideways (drifting / skidding), Y = forward
                Vector3 rel = Function.Call<Vector3>(N_GET_ENTITY_SPEED_VECTOR, car, true);
                sb.Append(JF("veh_lat_speed", rel.X, "F2"));
                sb.Append(JF("veh_fwd_speed", rel.Y, "F2"));
            }
            catch
            {
            }
        }
        sb.Append(JB("is_aircraft", isAircraft));

        // ---- slower scans (pedestrians / traffic / zone), refreshed every 3rd tick and cached
        richTick++;
        if (richSlowCache.Length == 0 || richTick % 3 == 1)
            richSlowCache = BuildSlowScanJson(player, car);
        sb.Append(richSlowCache);
        sb.Append(BuildClearanceJson(player, car));
        sb.Append(BuildExtraJson(player, car));
        sb.Append(JI("script_errors", totalScriptErrors));
        sb.Append(JI("script_recoveries", scriptRecoveries));
        sb.Append(JI("script_uptime_sec", (long)(DateTime.UtcNow - scriptStartedAt).TotalSeconds));
        sb.Append(JF("script_tick_ms", lastTickMs, "F1"));
        return sb.ToString();
    }

    // How far can it go before a wall / building / fence / object: three rays (straight ahead, 35 degrees left / right), 30 m, from knee/bonnet height.
    // clear_front / clear_left / clear_right = metres to the first obstacle (30 = free). Walls cannot be seen in any other telemetry field.
    private string BuildClearanceJson(Ped player, Vehicle car)
    {
        double front = 30.0, left = 30.0, right = 30.0;
        try
        {
            double yaw;
            Vector3 origin;
            if (car != null)
            {
                yaw = car.Heading;
                origin = car.Position;
            }
            else
            {
                yaw = Function.Call<Vector3>(Hash.GET_GAMEPLAY_CAM_ROT, 2).Z;
                origin = player.Position;
            }
            origin.Z += 0.6f;
            front = CastClear(origin, yaw, 0.0, player, car);
            left = CastClear(origin, yaw, 35.0, player, car);
            right = CastClear(origin, yaw, -35.0, player, car);
        }
        catch
        {
        }
        return JF("clear_front", front, "F1") + JF("clear_left", left, "F1") + JF("clear_right", right, "F1");
    }

    // GTA heading: 0 = north (+Y), 90 = west (-X); a positive offset turns to the LEFT.
    private double CastClear(Vector3 origin, double yawDeg, double offsetDeg, Ped player, Vehicle car)
    {
        double a = (yawDeg + offsetDeg) * Math.PI / 180.0;
        float tx = origin.X + (float)(-Math.Sin(a) * 30.0);
        float ty = origin.Y + (float)(Math.Cos(a) * 30.0);
        int ignore = car != null ? car.Handle : player.Handle;
        int ray = Function.Call<int>(N_CAST_RAY_POINT_TO_POINT, origin.X, origin.Y, origin.Z, tx, ty, origin.Z, 17, ignore, 7);
        OutputArgument hit = new OutputArgument();
        OutputArgument end = new OutputArgument();
        OutputArgument normal = new OutputArgument();
        OutputArgument ent = new OutputArgument();
        Function.Call<int>(N_GET_RAYCAST_RESULT, ray, hit, end, normal, ent);
        if (!hit.GetResult<bool>())
            return 30.0;
        Vector3 e = end.GetResult<Vector3>();
        double dx = e.X - origin.X, dy = e.Y - origin.Y;
        return FiniteOrZero(Math.Min(30.0, Math.Sqrt(dx * dx + dy * dy)));
    }

    private string BuildSlowScanJson(Ped player, Vehicle car)
    {
        int pedsNearby = 0;
        int attackers = 0;
        int vehsNearby = 0;
        int policeVehs = 0;
        double pedAhead = -1.0;
        double trafficNearest = -1.0;
        double trafficAhead = -1.0;
        Vector3 p = player.Position;

        try
        {
            Ped[] peds = World.GetNearbyPeds(player, 40.0f);
            if (peds != null)
            {
                foreach (Ped ped in peds)
                {
                    if (ped == null || !ped.Exists() || ped == player || ped.IsDead)
                        continue;
                    double dx = ped.Position.X - p.X;
                    double dy = ped.Position.Y - p.Y;
                    double d = Math.Sqrt(dx * dx + dy * dy);
                    if (d <= 30.0)
                    {
                        pedsNearby++;
                        if (Math.Abs(SignedTurnDegrees(player, ped.Position)) < 30.0 && (pedAhead < 0.0 || d < pedAhead))
                            pedAhead = d;
                    }
                    if (NB(N_IS_PED_IN_COMBAT, ped, player))
                        attackers++;
                }
            }
        }
        catch
        {
        }

        try
        {
            Vehicle[] vehs = World.GetNearbyVehicles(player, 80.0f);
            if (vehs != null)
            {
                foreach (Vehicle v in vehs)
                {
                    if (v == null || !v.Exists() || v == car)
                        continue;
                    double dx = v.Position.X - p.X;
                    double dy = v.Position.Y - p.Y;
                    double d = Math.Sqrt(dx * dx + dy * dy);
                    if (NI(N_GET_VEHICLE_CLASS, v) == 18)
                        policeVehs++;
                    if (d > 60.0)
                        continue;
                    if (d <= 40.0)
                        vehsNearby++;
                    if (trafficNearest < 0.0 || d < trafficNearest)
                        trafficNearest = d;
                    if (Math.Abs(SignedTurnDegrees(player, v.Position)) < 30.0 && (trafficAhead < 0.0 || d < trafficAhead))
                        trafficAhead = d;
                }
            }
        }
        catch
        {
        }

        string zone = "";
        int hour = 0;
        try
        {
            zone = Function.Call<string>(N_GET_NAME_OF_ZONE, p.X, p.Y, p.Z);
            hour = NI(N_GET_CLOCK_HOURS);
        }
        catch
        {
        }

        return JI("peds_nearby", pedsNearby)
            + JI("attackers", attackers)
            + JF("ped_ahead_dist", pedAhead, "F1")
            + JI("vehs_nearby", vehsNearby)
            + JI("police_vehs_nearby", policeVehs)
            + JF("traffic_nearest_dist", trafficNearest, "F1")
            + JF("traffic_ahead_dist", trafficAhead, "F1")
            + JS("zone", zone)
            + JI("hour", hour);
    }

    // =====================================================================================================
    // User-defined extra telemetry: edit scripts\telemetry_extra.txt (hot-reloaded every 3 s, no recompiling).
    // One query per line:   name|0xNATIVEHASH|returnType|arg,arg,...
    //   returnType: bool | int | uint | float | string | vec3
    //   args: ped | player | veh | true | false | i:123 | f:1.5 | s:text | pos_x | pos_y | pos_z
    // Result is sent as  x_<name>  (vec3 as x_<name>_x/_y/_z).  Hashes are in ScriptHookV SDK natives.h.
    // =====================================================================================================
    private class ExtraQuery
    {
        public string Name;
        public Hash H;
        public string Ret;
        public string[] Args;
    }

    private List<ExtraQuery> extraQueries = new List<ExtraQuery>();
    private DateTime extraCheckedAt = DateTime.MinValue;
    private DateTime extraFileStamp = DateTime.MinValue;
    private string extraCache = "";
    private int extraTick = 0;
    private readonly string extraPath = System.IO.Path.Combine("scripts", "telemetry_extra.txt");

    private static string SafeName(string raw)
    {
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < raw.Length; i++)
        {
            char c = raw[i];
            b.Append(char.IsLetterOrDigit(c) || c == '_' ? c : '_');
        }
        return b.ToString();
    }

    private void ReloadExtras()
    {
        try
        {
            DateTime now = DateTime.UtcNow;
            if ((now - extraCheckedAt).TotalSeconds < 3.0)
                return;
            extraCheckedAt = now;
            if (!System.IO.File.Exists(extraPath))
            {
                extraQueries = new List<ExtraQuery>();
                extraFileStamp = DateTime.MinValue;
                return;
            }
            DateTime stamp = System.IO.File.GetLastWriteTimeUtc(extraPath);
            if (stamp == extraFileStamp)
                return;
            extraFileStamp = stamp;
            List<ExtraQuery> list = new List<ExtraQuery>();
            foreach (string rawLine in System.IO.File.ReadAllLines(extraPath))
            {
                string line = rawLine.Trim();
                if (line.Length == 0 || line[0] == '#')
                    continue;
                string[] f = line.Split('|');
                if (f.Length < 3)
                    continue;
                string hs = f[1].Trim();
                if (hs.StartsWith("0x") || hs.StartsWith("0X"))
                    hs = hs.Substring(2);
                ulong hv;
                if (!ulong.TryParse(hs, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out hv))
                    continue;
                ExtraQuery q = new ExtraQuery();
                q.Name = SafeName(f[0].Trim());
                q.H = (Hash)hv;
                q.Ret = f[2].Trim().ToLowerInvariant();
                q.Args = (f.Length > 3 && f[3].Trim().Length > 0) ? f[3].Split(',') : new string[0];
                list.Add(q);
                if (list.Count >= 60)
                    break;
            }
            extraQueries = list;
            extraCache = "";
        }
        catch
        {
        }
    }

    private InputArgument[] BuildExtraArgs(string[] spec, Ped player, Vehicle car)
    {
        List<InputArgument> args = new List<InputArgument>();
        Vector3 pos = player.Position;
        for (int i = 0; i < spec.Length; i++)
        {
            string a = spec[i].Trim();
            string low = a.ToLowerInvariant();
            if (low == "ped")
                args.Add(player);
            else if (low == "player")
                args.Add(Game.Player);
            else if (low == "veh")
            {
                if (car != null && car.Exists())
                    args.Add(car);
                else
                    args.Add(0);
            }
            else if (low == "true")
                args.Add(true);
            else if (low == "false")
                args.Add(false);
            else if (low == "pos_x")
                args.Add(pos.X);
            else if (low == "pos_y")
                args.Add(pos.Y);
            else if (low == "pos_z")
                args.Add(pos.Z);
            else if (low.StartsWith("i:"))
            {
                int iv;
                if (int.TryParse(a.Substring(2), NumberStyles.Integer, CultureInfo.InvariantCulture, out iv))
                    args.Add(iv);
            }
            else if (low.StartsWith("f:"))
            {
                float fv;
                if (float.TryParse(a.Substring(2), NumberStyles.Float, CultureInfo.InvariantCulture, out fv))
                    args.Add(fv);
            }
            else if (low.StartsWith("s:"))
                args.Add(a.Substring(2));
        }
        return args.ToArray();
    }

    private string BuildExtraJson(Ped player, Vehicle car)
    {
        ReloadExtras();
        if (extraQueries.Count == 0)
            return "";
        extraTick++;
        if (extraCache.Length > 0 && extraTick % 3 != 0)
            return extraCache;
        StringBuilder sb = new StringBuilder();
        foreach (ExtraQuery q in extraQueries)
        {
            try
            {
                InputArgument[] a = BuildExtraArgs(q.Args, player, car);
                string key = "x_" + q.Name;
                if (q.Ret == "bool")
                    sb.Append(JB(key, Function.Call<bool>(q.H, a)));
                else if (q.Ret == "int")
                    sb.Append(JI(key, Function.Call<int>(q.H, a)));
                else if (q.Ret == "uint")
                    sb.Append(JI(key, (long)Function.Call<uint>(q.H, a)));
                else if (q.Ret == "float")
                    sb.Append(JF(key, Function.Call<float>(q.H, a), "F3"));
                else if (q.Ret == "string")
                    sb.Append(JS(key, Function.Call<string>(q.H, a)));
                else if (q.Ret == "vec3")
                {
                    Vector3 v = Function.Call<Vector3>(q.H, a);
                    sb.Append(JF(key + "_x", v.X, "F2"));
                    sb.Append(JF(key + "_y", v.Y, "F2"));
                    sb.Append(JF(key + "_z", v.Z, "F2"));
                }
            }
            catch
            {
                // one bad query line must never break the packet
            }
        }
        extraCache = sb.ToString();
        return extraCache;
    }

    private double lastNearestVehSpeed = -1.0;  // speed (m/s) of the vehicle reported as nearest_veh_*: -1 = none

    private string BuildCombatJson(Ped player, int wantedLevel, bool onFoot)
    {
        int copsNearby;
        double copDist, copAngle;
        ScanCops(player, out copsNearby, out copDist, out copAngle);

        double fireDist = -1.0;
        bool hasGun = false;
        bool shooting = false;
        try
        {
            hasGun = Function.Call<uint>(N_GET_SELECTED_PED_WEAPON, player) != UnarmedHash;
            shooting = Function.Call<bool>(N_IS_PED_SHOOTING, player);
        }
        catch
        {
        }
        if (onFoot)
        {
            double d;
            Ped target = FindFireTarget(player, wantedLevel, out d);
            if (target != null)
                fireDist = d;
        }

        return ",\"cops_nearby\":" + copsNearby.ToString(CultureInfo.InvariantCulture)
            + ",\"nearest_cop_dist\":" + copDist.ToString("F2", CultureInfo.InvariantCulture)
            + ",\"nearest_cop_angle\":" + copAngle.ToString("F1", CultureInfo.InvariantCulture)
            + ",\"cops_hit\":" + totalCopsHit.ToString(CultureInfo.InvariantCulture)
            + ",\"cops_killed\":" + totalCopsKilled.ToString(CultureInfo.InvariantCulture)
            + ",\"damage_dealt\":" + totalDamageDealt.ToString(CultureInfo.InvariantCulture)
            + ",\"hit_events\":" + totalHitEvents.ToString(CultureInfo.InvariantCulture)
            + ",\"veh_hit_events\":" + totalVehHitEvents.ToString(CultureInfo.InvariantCulture)
            + ",\"veh_damage_dealt\":" + totalVehDamageDealt.ToString(CultureInfo.InvariantCulture)
            + ",\"dead_seen\":" + totalDeadSeen.ToString(CultureInfo.InvariantCulture)
            + ",\"has_gun\":" + (hasGun ? "true" : "false")
            + ",\"is_shooting\":" + (shooting ? "true" : "false")
            + ",\"fire_target_dist\":" + fireDist.ToString("F2", CultureInfo.InvariantCulture);
    }

    private void DoFire(Ped player, int wantedLevel)
    {
        try
        {
            double d;
            Ped target = FindFireTarget(player, wantedLevel, out d);
            if (target == null)
                return;
            uint sel = Function.Call<uint>(N_GET_SELECTED_PED_WEAPON, player);
            if (sel == UnarmedHash)
                Function.Call(N_SET_CURRENT_PED_WEAPON, player, PistolHash, true);
            Vector3 tp = target.Position;
            Function.Call(N_SET_PED_SHOOTS_AT_COORD, player, tp.X, tp.Y, tp.Z + 0.35f, true);
        }
        catch
        {
        }
    }

    private static double FiniteOrZero(double val)
    {
        return (double.IsNaN(val) || double.IsInfinity(val)) ? 0.0 : val;
    }

    private static double SignedTurnDegrees(Ped player, Vector3 targetPos)
    {
        Vector3 p = player.Position;
        double dx = targetPos.X - p.X;
        double dy = targetPos.Y - p.Y;
        // GTA V world heading: 0=North (+Y), 90=West (-X), 180=South (-Y), 270=East (+X)
        double targetHeading = Math.Atan2(-dx, dy) * (180.0 / Math.PI);
        double camYaw = player.Heading;
        try
        {
            Vector3 camRot = Function.Call<Vector3>(Hash.GET_GAMEPLAY_CAM_ROT, 2);
            camYaw = camRot.Z;
        }
        catch
        {
        }
        double signedRight = ((camYaw - targetHeading + 540.0) % 360.0) - 180.0;
        return FiniteOrZero(signedRight);
    }

    private void SendJson(string json)
    {
        byte[] data = Encoding.UTF8.GetBytes(json);
        udpClient.Send(data, data.Length, host, port);
    }

    private void FindNearestTargets(
        Ped player,
        Vehicle excludeVeh,
        out int vehId,
        out double vehDist,
        out double vehAngle,
        out int altVehId,
        out double altVehDist,
        out double altVehAngle,
        out double pedDist,
        out double pedAngle,
        out bool threatCombat
    )
    {
        vehId = -1;
        vehDist = -1.0;
        vehAngle = 0.0;
        altVehId = -1;
        altVehDist = -1.0;
        altVehAngle = 0.0;
        pedDist = -1.0;
        pedAngle = 0.0;
        threatCombat = false;

        Vector3 p = player.Position;
        Vehicle[] vehicles = World.GetNearbyVehicles(player, 120.0f);
        double bestVehSq = double.MaxValue;
        double secondVehSq = double.MaxValue;
        double bestVehCost = double.MaxValue;   // distance + a penalty for speed: a parked / stopped car is the better target than one driving past
        double secondVehCost = double.MaxValue;
        double bestVehSpeed = -1.0;
        Vehicle bestVeh = null;
        Vehicle secondVeh = null;
        if (vehicles != null)
        {
            foreach (Vehicle v in vehicles)
            {
                if (v == null || !v.Exists() || v == excludeVeh)
                    continue;
                if (!v.IsDriveable || v.EngineHealth < 350.0f || v.BodyHealth < 350.0f)
                    continue;
                int lockStatus = Function.Call<int>(Hash.GET_VEHICLE_DOOR_LOCK_STATUS, v);
                if (lockStatus == 2 || lockStatus == 3 || lockStatus == 10)
                    continue;
                Vector3 vp = v.Position;
                double dsq = (vp.X - p.X) * (vp.X - p.X) + (vp.Y - p.Y) * (vp.Y - p.Y);
                double vSpeed = 0.0;
                try { vSpeed = Math.Abs((double)v.Speed); } catch { vSpeed = 0.0; }
                double cost = Math.Sqrt(dsq) + 6.0 * vSpeed;
                if (cost < bestVehCost)
                {
                    secondVehSq = bestVehSq;
                    secondVehCost = bestVehCost;
                    secondVeh = bestVeh;
                    bestVehSq = dsq;
                    bestVehCost = cost;
                    bestVehSpeed = vSpeed;
                    bestVeh = v;
                }
                else if (cost < secondVehCost)
                {
                    secondVehSq = dsq;
                    secondVehCost = cost;
                    secondVeh = v;
                }
            }
        }
        lastNearestVehSpeed = bestVehSpeed;
        if (bestVeh != null)
        {
            vehId = bestVeh.Handle;
            vehDist = FiniteOrZero(Math.Sqrt(bestVehSq));
            vehAngle = SignedTurnDegrees(player, bestVeh.Position);
        }
        if (secondVeh != null)
        {
            altVehId = secondVeh.Handle;
            altVehDist = FiniteOrZero(Math.Sqrt(secondVehSq));
            altVehAngle = SignedTurnDegrees(player, secondVeh.Position);
        }

        Ped[] peds = World.GetNearbyPeds(player, 12.0f);
        double bestPedSq = double.MaxValue;
        Ped bestPed = null;
        if (peds != null)
        {
            foreach (Ped ped in peds)
            {
                if (ped == null || !ped.Exists() || ped == player || ped.IsDead)
                    continue;
                Vector3 ep = ped.Position;
                double dsq = (ep.X - p.X) * (ep.X - p.X) + (ep.Y - p.Y) * (ep.Y - p.Y);
                if (ped.IsInCombat && dsq < 25.0)
                    threatCombat = true;
                if (dsq < bestPedSq)
                {
                    bestPedSq = dsq;
                    bestPed = ped;
                }
            }
        }
        if (bestPed != null)
        {
            pedDist = FiniteOrZero(Math.Sqrt(bestPedSq));
            pedAngle = SignedTurnDegrees(player, bestPed.Position);
        }
    }

    private void UpdateActionAndWaterFlags(Ped player, Vehicle car, out bool inWater, out bool isSwimming, out bool inBoat)
    {
        inWater = false;
        isSwimming = false;
        inBoat = false;
        try
        {
            inWater = Function.Call<bool>(Hash.IS_ENTITY_IN_WATER, player)
                || (car != null && car.Exists() && Function.Call<bool>(Hash.IS_ENTITY_IN_WATER, car));
            isSwimming = Function.Call<bool>(Hash.IS_PED_SWIMMING, player)
                || Function.Call<bool>(Hash.IS_PED_SWIMMING_UNDER_WATER, player);
            inBoat = (car != null && car.Exists()) && Function.Call<bool>(Hash.IS_PED_IN_ANY_BOAT, player);
        }
        catch
        {
        }

        try
        {
            if (damagedPedIds.Count > 512) damagedPedIds.Clear();
            if (killedPedIds.Count > 512) killedPedIds.Clear();
            if (damagedVehIds.Count > 256) damagedVehIds.Clear();
            if (damagedCopIds.Count > 512) damagedCopIds.Clear();
            if (lastPedHealth.Count > 1024) lastPedHealth.Clear();
            if (headHitPedIds.Count > 512) headHitPedIds.Clear();
            if (headshotPedIds.Count > 512) headshotPedIds.Clear();
            if (killedCopIds.Count > 512) killedCopIds.Clear();

            bool aggressiveRecently = false;
            try
            {
                if (Function.Call<bool>(N_IS_PED_SHOOTING, player) || Function.Call<bool>(N_IS_PED_IN_MELEE_COMBAT, player))
                    lastAggressionAt = DateTime.UtcNow;
                aggressiveRecently = (DateTime.UtcNow - lastAggressionAt).TotalSeconds < 2.5;
            }
            catch
            {
            }
            Ped[] nearPeds = World.GetNearbyPeds(player, 45.0f);
            if (nearPeds != null)
            {
                foreach (Ped p in nearPeds)
                {
                    if (p == null || !p.Exists() || p == player)
                        continue;
                    bool hitByUs = p.HasBeenDamagedBy(player) || (car != null && car.Exists() && p.HasBeenDamagedBy(car));
                    if (!hitByUs)
                    {
                        try
                        {
                            hitByUs = Function.Call<bool>(N_HAS_ENTITY_BEEN_DAMAGED_BY_ENTITY, p, player, true);
                        }
                        catch
                        {
                        }
                    }
                    bool pedDead = p.IsDead;
                    if (!pedDead)
                    {
                        try
                        {
                            pedDead = Function.Call<bool>(N_IS_PED_DEAD_OR_DYING, p, true);
                        }
                        catch
                        {
                        }
                    }
                    // Every health point an NPC loses while we are its last damager counts (bullets, punches,
                    // car hits) - not only the first hit on each ped.
                    int hpNow = (int)p.Health;
                    int hpPrev;
                    if (lastPedHealth.TryGetValue(p.Handle, out hpPrev) && hpNow < hpPrev && hitByUs)
                    {
                        totalDamageDealt += hpPrev - hpNow;
                        totalHitEvents++;
                        try
                        {
                            // Which bone took the hit? Head / neck = headshot. Cleared right after reading so
                            // the same hit is never counted twice on the next tick.
                            OutputArgument hitBone = new OutputArgument();
                            if (Function.Call<bool>(N_GET_PED_LAST_DAMAGE_BONE, p, hitBone))
                                RecordBodyHit(p.Handle, hitBone.GetResult<int>());
                            Function.Call(N_CLEAR_PED_LAST_DAMAGE_BONE, p);
                        }
                        catch
                        {
                        }
                    }
                    lastPedHealth[p.Handle] = hpNow;
                    if (pedDead && deadSeenIds.Add(p.Handle))
                        totalDeadSeen++; // diagnostic: NPCs seen dying nearby, whoever killed them
                    // Kill attribution, three independent ways (the old single check never fired in practice):
                    //  1) we were the last damager, 2) the game says we are the source of death,
                    //  3) it died within 12 m of us right after we shot / fought (fallback)
                    bool killedByUs = hitByUs;
                    if (!killedByUs && pedDead)
                    {
                        try
                        {
                            killedByUs = Function.Call<int>(N_GET_PED_KILLER, p) == player.Handle;
                        }
                        catch
                        {
                            killedByUs = false;
                        }
                        if (!killedByUs && aggressiveRecently)
                        {
                            double kdx = p.Position.X - player.Position.X;
                            double kdy = p.Position.Y - player.Position.Y;
                            killedByUs = (kdx * kdx + kdy * kdy) <= 144.0;
                        }
                    }
                    if (!killedByUs)
                        continue;
                    if (hitByUs && damagedPedIds.Add(p.Handle))
                        totalPedsHit++;
                    if (pedDead && killedPedIds.Add(p.Handle))
                    {
                        totalKills++;
                        bool headKill = headHitPedIds.Contains(p.Handle);
                        if (!headKill)
                        {
                            try
                            {
                                OutputArgument boneArg = new OutputArgument();
                                if (Function.Call<bool>(N_GET_PED_LAST_DAMAGE_BONE, p, boneArg))
                                {
                                    int killBone = boneArg.GetResult<int>();
                                    headKill = killBone == HeadBone || killBone == NeckBone;
                                }
                            }
                            catch
                            {
                            }
                        }
                        if (headKill && headshotPedIds.Add(p.Handle))
                            headshotKills++;
                    }
                    if (IsCopPed(p))
                    {
                        if (damagedCopIds.Add(p.Handle))
                            totalCopsHit++;
                        if (pedDead && killedCopIds.Add(p.Handle))
                            totalCopsKilled++;
                    }
                }
            }

            // Vehicles hurt by OUR shots / punches (not by our own car): shooting a car, its tyres or its driver's car is a hit too.
            Vehicle[] shotVehs = World.GetNearbyVehicles(player, 70.0f);
            if (shotVehs != null)
            {
                foreach (Vehicle sv in shotVehs)
                {
                    if (sv == null || !sv.Exists() || (car != null && car.Exists() && sv == car))
                        continue;
                    float hpNow = sv.BodyHealth + sv.EngineHealth;
                    float hpWas;
                    bool known = vehHealthPrev.TryGetValue(sv.Handle, out hpWas);
                    vehHealthPrev[sv.Handle] = hpNow;
                    // a WORKING vehicle that we damaged is a hit, even when the bullet only scratched it (health may not move by 0.5);
                    // a wreck (no health left before the shot) pays nothing, so shooting burnt cars is not farmed.
                    if (!known || hpWas < 50.0f)
                        continue;
                    bool byUs = false;
                    try
                    {
                        byUs = Function.Call<bool>(N_HAS_ENTITY_BEEN_DAMAGED_BY_ENTITY, sv, player, true);
                    }
                    catch
                    {
                    }
                    if (byUs)
                    {
                        totalVehHitEvents++;
                        totalVehDamageDealt += (int)Math.Max(0.0f, Math.Min(2000.0f, hpWas - hpNow));
                        try
                        {
                            Function.Call(N_CLEAR_ENTITY_LAST_DAMAGE_ENTITY, sv);
                        }
                        catch
                        {
                        }
                    }
                }
                if (vehHealthPrev.Count > 300)
                    vehHealthPrev.Clear();
            }

            if (car != null && car.Exists())
            {
                Vehicle[] nearVehs = World.GetNearbyVehicles(player, 18.0f);
                if (nearVehs != null)
                {
                    foreach (Vehicle v in nearVehs)
                    {
                        if (v == null || !v.Exists() || v == car)
                            continue;
                        if (v.HasBeenDamagedBy(car) && damagedVehIds.Add(v.Handle))
                            totalVehsHit++;
                    }
                }
            }
        }
        catch
        {
        }
    }

    private void OnTick(object sender, EventArgs e)
    {
        System.Diagnostics.Stopwatch tickWatch = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            Ped player = Game.Player.Character;
            if (player == null || !player.Exists())
                return;

            int wantedLevel = Game.Player.WantedLevel;
            double playerHealth = FiniteOrZero(player.Health);
            bool isDead = player.IsDead;

            PumpCommands();
            EnsureLoadout(player);

            bool starsFlashing = false;
            if (wantedLevel > 0)
            {
                try
                {
                    // ARE_PLAYER_STARS_GREYED_OUT (police lost line-of-sight; hiding clears wanted)
                    starsFlashing = Function.Call<bool>((Hash)0x0A6EB355EE14A2DB, Game.Player);
                }
                catch
                {
                    starsFlashing = false;
                }
            }

            Vehicle car = player.IsInVehicle() ? player.CurrentVehicle : null;
            bool inVehicle = (car != null && car.Exists());
            bool enteringVehicle = false;
            if (!inVehicle && !isDead)
            {
                try
                {
                    enteringVehicle = Function.Call<bool>(Hash.IS_PED_GETTING_INTO_A_VEHICLE, player)
                        || Function.Call<bool>(Hash.IS_PED_IN_ANY_VEHICLE, player, true);
                }
                catch
                {
                    enteringVehicle = false;
                }
            }

            bool inWater, isSwimming, inBoat;
            UpdateActionAndWaterFlags(player, car, out inWater, out isSwimming, out inBoat);

            double camPlayerAngle = 0.0;
            double camPitch = -8.0;
            try
            {
                Vector3 camRot = Function.Call<Vector3>(Hash.GET_GAMEPLAY_CAM_ROT, 2);
                camPitch = FiniteOrZero(camRot.X);
                camPlayerAngle = FiniteOrZero(((camRot.Z - player.Heading + 540.0) % 360.0) - 180.0);
            }
            catch
            {
            }

            int vehId, altVehId;
            double vehDist, vehAngle, altVehDist, altVehAngle, pedDist, pedAngle;
            bool threatCombat;

            if (!inVehicle || isDead)
            {
                idleTicks = 0;
                if (pendingFire && !isDead)
                    DoFire(player, wantedLevel);
                pendingFire = false;

                FindNearestTargets(player, null, out vehId, out vehDist, out vehAngle, out altVehId, out altVehDist, out altVehAngle, out pedDist, out pedAngle, out threatCombat);
                Vector3 pp = player.Position;
                double onFootRoadDist = -1.0;
                double onFootRoadAngle = 0.0;
                OutputArgument rPosArg = new OutputArgument();
                OutputArgument rHdgArg = new OutputArgument();
                if (Function.Call<bool>(Hash.GET_CLOSEST_VEHICLE_NODE_WITH_HEADING, pp.X, pp.Y, pp.Z, rPosArg, rHdgArg, 1, 3.0f, 0))
                {
                    Vector3 rPos = rPosArg.GetResult<Vector3>();
                    onFootRoadDist = FiniteOrZero(Math.Sqrt((pp.X - rPos.X) * (pp.X - rPos.X) + (pp.Y - rPos.Y) * (pp.Y - rPos.Y)));
                    onFootRoadAngle = SignedTurnDegrees(player, rPos);
                }

                string onFootJson = "{\"in_vehicle\":false"
                    + ",\"speed\":" + NF(N_GET_ENTITY_SPEED, player).ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"road_dist\":0.0"
                    + ",\"on_road\":false"
                    + ",\"heading_diff\":0.0"
                    + ",\"crashed\":false"
                    + ",\"body_health\":1000.0"
                    + ",\"engine_health\":1000.0"
                    + ",\"is_driveable\":false"
                    + ",\"player_health\":" + playerHealth.ToString("F1", CultureInfo.InvariantCulture)
                    + ",\"is_dead\":" + (isDead ? "true" : "false")
                    + ",\"wanted_level\":" + wantedLevel.ToString(CultureInfo.InvariantCulture)
                    + ",\"stars_flashing\":" + (starsFlashing ? "true" : "false")
                    + ",\"pos_x\":" + FiniteOrZero(pp.X).ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"pos_y\":" + FiniteOrZero(pp.Y).ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"nearest_road_dist\":" + onFootRoadDist.ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"nearest_road_angle\":" + onFootRoadAngle.ToString("F1", CultureInfo.InvariantCulture)
                    + ",\"nearest_veh_id\":" + vehId.ToString(CultureInfo.InvariantCulture)
                    + ",\"nearest_veh_dist\":" + vehDist.ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"nearest_veh_speed\":" + lastNearestVehSpeed.ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"nearest_veh_angle\":" + vehAngle.ToString("F1", CultureInfo.InvariantCulture)
                    + ",\"alt_veh_id\":" + altVehId.ToString(CultureInfo.InvariantCulture)
                    + ",\"alt_veh_dist\":" + altVehDist.ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"alt_veh_angle\":" + altVehAngle.ToString("F1", CultureInfo.InvariantCulture)
                    + ",\"nearest_ped_dist\":" + pedDist.ToString("F2", CultureInfo.InvariantCulture)
                    + ",\"nearest_ped_angle\":" + pedAngle.ToString("F1", CultureInfo.InvariantCulture)
                    + ",\"threat_combat\":" + (threatCombat ? "true" : "false")
                    + ",\"in_water\":" + (inWater ? "true" : "false")
                    + ",\"is_swimming\":" + (isSwimming ? "true" : "false")
                    + ",\"in_boat\":" + (inBoat ? "true" : "false")
                    + ",\"entering_vehicle\":" + (enteringVehicle ? "true" : "false")
                    + ",\"cam_player_angle\":" + camPlayerAngle.ToString("F1", CultureInfo.InvariantCulture)
                    + ",\"cam_pitch\":" + camPitch.ToString("F1", CultureInfo.InvariantCulture)
                    + ",\"peds_hit\":" + totalPedsHit.ToString(CultureInfo.InvariantCulture)
                    + ",\"kills\":" + totalKills.ToString(CultureInfo.InvariantCulture)
                    + ",\"vehs_hit\":" + totalVehsHit.ToString(CultureInfo.InvariantCulture)
                    + BuildCombatJson(player, wantedLevel, true)
                    + BuildRichJson(player, null, false, wantedLevel)
                    + "}";
                SendJson(onFootJson);
                consecutiveErrors = 0;
                lastTickMs = tickWatch.Elapsed.TotalMilliseconds;
                return;
            }

            idleTicks = 0;
            Vector3 pos = car.Position;
            double speed = FiniteOrZero(car.Speed);

            OutputArgument outPos = new OutputArgument();
            OutputArgument outHeading = new OutputArgument();
            bool foundNode = Function.Call<bool>(
                Hash.GET_CLOSEST_VEHICLE_NODE_WITH_HEADING,
                pos.X, pos.Y, pos.Z,
                outPos, outHeading,
                1, 3.0f, 0
            );

            double roadDist = 0.0;
            double headingDiff = 0.0;
            double vehRoadDist = -1.0;   // the nearest road node: how far, and on which side of the car (the coach steers back onto the road with it)
            double vehRoadAngle = 0.0;
            if (foundNode)
            {
                Vector3 roadPos = outPos.GetResult<Vector3>();
                float roadHeading = outHeading.GetResult<float>();
                double dx = pos.X - roadPos.X;
                double dy = pos.Y - roadPos.Y;
                roadDist = FiniteOrZero(Math.Sqrt(dx * dx + dy * dy));
                headingDiff = FiniteOrZero(((car.Heading - roadHeading + 540.0) % 360.0) - 180.0);
                vehRoadDist = roadDist;
                double toRoad = Math.Atan2(-(roadPos.X - pos.X), roadPos.Y - pos.Y) * (180.0 / Math.PI);  // GTA heading of the direction to the node
                vehRoadAngle = FiniteOrZero(((car.Heading - toRoad + 540.0) % 360.0) - 180.0);          // > 0: the road is to the RIGHT of the car
            }

            bool onRoad = Function.Call<bool>(Hash.IS_POINT_ON_ROAD, pos.X, pos.Y, pos.Z, car);
            bool crashed = Function.Call<bool>(Hash.HAS_ENTITY_COLLIDED_WITH_ANYTHING, car);
            double bodyHealth = FiniteOrZero(car.BodyHealth);
            double engineHealth = FiniteOrZero(car.EngineHealth);
            bool isDriveable = car.IsDriveable;
            string json = "{\"in_vehicle\":true"
                + ",\"veh_id\":" + car.Handle.ToString(CultureInfo.InvariantCulture)
                + ",\"speed\":" + speed.ToString("F2", CultureInfo.InvariantCulture)
                + ",\"road_dist\":" + roadDist.ToString("F2", CultureInfo.InvariantCulture)
                + ",\"on_road\":" + (onRoad ? "true" : "false")
                + ",\"heading_diff\":" + headingDiff.ToString("F1", CultureInfo.InvariantCulture)
                + ",\"nearest_road_dist\":" + vehRoadDist.ToString("F2", CultureInfo.InvariantCulture)
                + ",\"nearest_road_angle\":" + vehRoadAngle.ToString("F1", CultureInfo.InvariantCulture)
                + ",\"crashed\":" + (crashed ? "true" : "false")
                + ",\"body_health\":" + bodyHealth.ToString("F1", CultureInfo.InvariantCulture)
                + ",\"engine_health\":" + engineHealth.ToString("F1", CultureInfo.InvariantCulture)
                + ",\"is_driveable\":" + (isDriveable ? "true" : "false")
                + ",\"player_health\":" + playerHealth.ToString("F1", CultureInfo.InvariantCulture)
                + ",\"is_dead\":" + (isDead ? "true" : "false")
                + ",\"wanted_level\":" + wantedLevel.ToString(CultureInfo.InvariantCulture)
                + ",\"stars_flashing\":" + (starsFlashing ? "true" : "false")
                + ",\"pos_x\":" + FiniteOrZero(pos.X).ToString("F2", CultureInfo.InvariantCulture)
                + ",\"pos_y\":" + FiniteOrZero(pos.Y).ToString("F2", CultureInfo.InvariantCulture)
                + ",\"in_water\":" + (inWater ? "true" : "false")
                + ",\"is_swimming\":" + (isSwimming ? "true" : "false")
                + ",\"in_boat\":" + (inBoat ? "true" : "false")
                + ",\"cam_player_angle\":" + camPlayerAngle.ToString("F1", CultureInfo.InvariantCulture)
                + ",\"cam_pitch\":" + camPitch.ToString("F1", CultureInfo.InvariantCulture)
                + ",\"peds_hit\":" + totalPedsHit.ToString(CultureInfo.InvariantCulture)
                + ",\"kills\":" + totalKills.ToString(CultureInfo.InvariantCulture)
                + ",\"vehs_hit\":" + totalVehsHit.ToString(CultureInfo.InvariantCulture)
                + BuildCombatJson(player, wantedLevel, false)
                + BuildRichJson(player, car, true, wantedLevel)
                + "}";
            pendingFire = false; // drive-by shooting is not supported; drop stale fire requests
            SendJson(json);
            consecutiveErrors = 0;
            lastTickMs = tickWatch.Elapsed.TotalMilliseconds;
        }
        catch (Exception ex)
        {
            idleTicks++;
            consecutiveErrors++;
            totalScriptErrors++;
            if (consecutiveErrors >= 5)
            {
                consecutiveErrors = 0;
                SoftRecover();
            }
            if (idleTicks >= 20)
            {
                idleTicks = 0;
                string safeMsg = ex.Message.Replace("\\", "/").Replace("\"", "'");
                SendJson("{\"in_vehicle\":false,\"speed\":0.0,\"road_dist\":0.0,\"on_road\":false,\"heading_diff\":0.0,\"crashed\":false,\"body_health\":1000.0,\"engine_health\":1000.0,\"is_driveable\":false,\"err\":\"" + safeMsg + "\"}");
            }
        }
    }
}
