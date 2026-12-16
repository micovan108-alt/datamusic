const fs = require('fs');
const planckModule = require('planck-js');
const planck = planckModule.default || planckModule;
const Vec2 = planck.Vec2;

const ARENA_COUNT = Number(process.env.ARENA_COUNT || 24);
const EPISODE_STEPS = Number(process.env.EPISODE_STEPS || 540);
const TARGET_GENS = Number(process.env.TARGET_GENS || 999999);
const LOCOMOTION_MODE = process.env.LOCOMOTION_MODE || 'mixed'; // 'walk_jump' | 'parkour' | 'mixed'
const IMITATION_START = Number(process.env.IMITATION_START || 0.55);
const IMITATION_MIN = Number(process.env.IMITATION_MIN || 0.15);
const PRETRAIN_STEPS = Number(process.env.PRETRAIN_STEPS || 2000);

const MAX_RUNTIME_HOURS = Number(process.env.MAX_RUNTIME_HOURS || 5);
const MAX_RUNTIME_MS = MAX_RUNTIME_HOURS * 60 * 60 * 1000;

const ALPHA_BRAIN_FILE = './brain_alpha.json';
const OMEGA_BRAIN_FILE = './brain_omega.json';

const CAT_ENV         = 0x0001;
const CAT_ALPHA_BODY  = 0x0002;
const CAT_OMEGA_BODY  = 0x0004;
const CAT_ALPHA_SWORD = 0x0008;
const CAT_OMEGA_SWORD = 0x0010;
const CAT_DUMMY       = 0x0020;

const clamp = (v, min, max) => Math.max(min, Math.min(max, v));

function gaussianRandom() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

class DeepNeuralNetwork {
    constructor(layerSizes, weights = null) {
        this.sizes = layerSizes;
        this.weights = [];
        this.biases = [];

        if (weights) {
            this.weights = JSON.parse(JSON.stringify(weights.w));
            this.biases = JSON.parse(JSON.stringify(weights.b));
        } else {
            for (let i = 0; i < layerSizes.length - 1; i++) {
                const rows = layerSizes[i + 1];
                const cols = layerSizes[i];
                const scale = Math.sqrt(2 / (cols + rows));
                this.weights.push(
                    Array.from({ length: rows }, () =>
                        Array.from({ length: cols }, () => (Math.random() * 2 - 1) * scale)
                    )
                );
                this.biases.push(Array.from({ length: rows }, () => 0));
            }
        }
    }

    predict(inputs) {
        let act = inputs;
        for (let l = 0; l < this.weights.length; l++) {
            const next = new Array(this.weights[l].length);
            const isLast = l === this.weights.length - 1;
            for (let r = 0; r < this.weights[l].length; r++) {
                let sum = this.biases[l][r];
                const row = this.weights[l][r];
                for (let c = 0; c < row.length; c++) sum += row[c] * act[c];
                if (isLast) {
                    next[r] = Math.tanh(sum);
                } else {
                    const z = clamp(sum, -10, 10);
                    next[r] = z / (1 + Math.exp(-z));
                }
            }
            act = next;
        }
        return act;
    }

    trainSupervised(inputs, targets, lr = 0.008) {
        const activations = [inputs];
        const preActs = [];
        let act = inputs;

        for (let l = 0; l < this.weights.length; l++) {
            const zArr = new Array(this.weights[l].length);
            const aArr = new Array(this.weights[l].length);
            const isLast = l === this.weights.length - 1;
            for (let r = 0; r < this.weights[l].length; r++) {
                let sum = this.biases[l][r];
                const row = this.weights[l][r];
                for (let c = 0; c < row.length; c++) sum += row[c] * act[c];
                zArr[r] = sum;
                if (isLast) {
                    aArr[r] = Math.tanh(sum);
                } else {
                    const z = clamp(sum, -10, 10);
                    aArr[r] = z / (1 + Math.exp(-z));
                }
            }
            preActs.push(zArr);
            activations.push(aArr);
            act = aArr;
        }

        const L = this.weights.length;
        let delta = new Array(this.sizes[L]);
        const outAct = activations[L];
        for (let r = 0; r < delta.length; r++) {
            delta[r] = clamp((outAct[r] - targets[r]) * (1 - outAct[r] * outAct[r]), -1.5, 1.5);
        }

        for (let l = L - 1; l >= 0; l--) {
            const prevAct = activations[l];
            const prevDelta = l > 0 ? new Array(this.sizes[l]).fill(0) : null;
            for (let r = 0; r < this.weights[l].length; r++) {
                const d = delta[r];
                this.biases[l][r] -= lr * d;
                const row = this.weights[l][r];
                for (let c = 0; c < row.length; c++) {
                    if (prevDelta) prevDelta[c] += row[c] * d;
                    row[c] -= lr * d * prevAct[c];
                }
            }
            if (prevDelta) {
                const zPrev = preActs[l - 1];
                for (let c = 0; c < prevDelta.length; c++) {
                    const z = clamp(zPrev[c], -10, 10);
                    const sig = 1 / (1 + Math.exp(-z));
                    prevDelta[c] = clamp(prevDelta[c] * (sig * (1 + z * (1 - sig))), -1.5, 1.5);
                }
                delta = prevDelta;
            }
        }
    }

    static antitheticPair(parent, sigma = 0.12) {
        const pos = new DeepNeuralNetwork(parent.sizes, parent.exportData());
        const neg = new DeepNeuralNetwork(parent.sizes, parent.exportData());
        for (let l = 0; l < parent.weights.length; l++) {
            for (let r = 0; r < parent.weights[l].length; r++) {
                const nb = gaussianRandom() * sigma;
                pos.biases[l][r] += nb;
                neg.biases[l][r] -= nb;
                for (let c = 0; c < parent.weights[l][r].length; c++) {
                    const nw = gaussianRandom() * sigma;
                    pos.weights[l][r][c] += nw;
                    neg.weights[l][r][c] -= nw;
                }
            }
        }
        return [pos, neg];
    }

    static crossoverAndMutate(p1, p2, rate = 0.12, power = 0.16) {
        const child = new DeepNeuralNetwork(p1.sizes, p1.exportData());
        for (let l = 0; l < child.weights.length; l++) {
            for (let r = 0; r < child.weights[l].length; r++) {
                if (Math.random() < 0.5) child.biases[l][r] = p2.biases[l][r];
                if (Math.random() < rate) child.biases[l][r] += gaussianRandom() * power;
                for (let c = 0; c < child.weights[l][r].length; c++) {
                    if (Math.random() < 0.5) child.weights[l][r][c] = p2.weights[l][r][c];
                    if (Math.random() < rate) child.weights[l][r][c] += gaussianRandom() * power;
                }
            }
        }
        return child;
    }

    exportData() {
        return { sizes: this.sizes, w: this.weights, b: this.biases };
    }
}

class ProceduralTeacher {
    static computeTeacherAction(params) {
        const { mode, distToTarget, radar, phase, step, parryWindow, torsoLean } = params;
        const sinL = Math.sin(phase);
        const cosL = Math.cos(phase);
        const sinR = Math.sin(phase + Math.PI);
        const cosR = Math.cos(phase + Math.PI);

        const obstacleAhead = (radar[0] > 0.10 || radar[1] > 0.10 || radar[1] < -0.45);
        const shouldMove = (mode === 'walk_jump' || mode === 'parkour') || (distToTarget > 1.55);
        const gaitDrive = shouldMove ? 0.96 : (distToTarget < 0.95 ? -0.45 : 0.12);

        let hipL   = gaitDrive * 0.65 * sinL + clamp(torsoLean * 0.72, -0.35, 0.35);
        let kneeL  = cosL > 0 ? -0.88 * cosL * Math.abs(gaitDrive) : 0.55;
        let ankleL = -0.35 * sinL * Math.abs(gaitDrive) - clamp(torsoLean * 0.5, -0.3, 0.3);

        let hipR   = gaitDrive * 0.65 * sinR + clamp(torsoLean * 0.72, -0.35, 0.35);
        let kneeR  = cosR > 0 ? -0.88 * cosR * Math.abs(gaitDrive) : 0.55;
        let ankleR = -0.35 * sinR * Math.abs(gaitDrive) - clamp(torsoLean * 0.5, -0.3, 0.3);

        if (obstacleAhead && (mode === 'walk_jump' || mode === 'parkour')) {
            const jumpCycle = Math.sin(step * 0.28);
            if (jumpCycle > 0.05) {
                hipL = 0.72; kneeL = -0.90; ankleL = 0.35;
                hipR = 0.52; kneeR = -0.68; ankleR = 0.35;
            } else {
                hipL = 0.45; kneeL = -0.50;
                hipR = 0.45; kneeR = -0.50;
            }
        }

        const shldL  = -gaitDrive * 0.50 * sinL + 0.15;
        const elbowL = 0.35 + 0.2 * Math.max(0, -sinL);
        const shldR  = 0.20 - gaitDrive * 0.25 * sinR;
        const elbowR = 0.40;
        const wristR = 0.10;

        return [
            clamp(hipL, -1, 1), clamp(kneeL, -1, 1), clamp(ankleL, -1, 1),
            clamp(hipR, -1, 1), clamp(kneeR, -1, 1), clamp(ankleR, -1, 1),
            clamp(shldL, -1, 1), clamp(elbowL, -1, 1),
            clamp(shldR, -1, 1), clamp(elbowR, -1, 1), clamp(wristR, -1, 1),
            clamp(gaitDrive, -1, 1)
        ];
    }
}

class Stickman {
    constructor(world, x, y, direction, brain, isAlpha) {
        this.world = world;
        this.dir = direction;
        this.brain = brain;
        this.isAlpha = isAlpha;

        this.hp = 100;
        this.fitness = 0;
        this.hitsLanded = 0;
        this.parries = 0;
        this.slashEnergy = 0;
        this.startX = x;
        this.maxReachedX = 0;
        this.hitCooldown = 0;
        this.parryWindow = 0;
        this.fallen = false;
        this.lastSupportFoot = null;
        this.doubleStanceFrames = 0;
        this.gaitPhase = isAlpha ? 0 : Math.PI * 0.5;

        const groupIndex = isAlpha ? -1 : -2;
        const bodyCat = isAlpha ? CAT_ALPHA_BODY : CAT_OMEGA_BODY;
        const bodyMask = CAT_ENV | CAT_DUMMY | (isAlpha ? (CAT_OMEGA_BODY | CAT_OMEGA_SWORD) : (CAT_ALPHA_BODY | CAT_ALPHA_SWORD));
        const swordCat = isAlpha ? CAT_ALPHA_SWORD : CAT_OMEGA_SWORD;
        const swordMask = CAT_ENV | CAT_DUMMY | (isAlpha ? (CAT_OMEGA_BODY | CAT_OMEGA_SWORD) : (CAT_ALPHA_BODY | CAT_ALPHA_SWORD));
        const limbFilter = { filterGroupIndex: groupIndex, filterCategoryBits: bodyCat, filterMaskBits: bodyMask };

        this.torso = world.createDynamicBody({ position: Vec2(x, y), linearDamping: 0.14, angularDamping: 0.65 });
        this.torso.createFixture(planck.Box(0.11, 0.36), { density: 2.3, friction: 0.6, ...limbFilter });

        this.head = world.createDynamicBody({ position: Vec2(x, y + 0.54), angularDamping: 0.45 });
        this.head.createFixture(planck.Circle(0.16), { density: 0.85, friction: 0.4, ...limbFilter });
        world.createJoint(planck.RevoluteJoint({ enableLimit: true, lowerAngle: -0.22, upperAngle: 0.22, enableMotor: true, maxMotorTorque: 24 }, this.torso, this.head, Vec2(x, y + 0.38)));

        const makePart = (px, py, hw, hh, density, friction = 0.9) => {
            const b = world.createDynamicBody({ position: Vec2(px, py), linearDamping: 0.10, angularDamping: 0.35 });
            b.createFixture(planck.Box(hw, hh), { density, friction, ...limbFilter });
            return b;
        };

        this.thighL = makePart(x - 0.02, y - 0.56, 0.068, 0.22, 1.65);
        this.shinL  = makePart(x - 0.02, y - 0.98, 0.056, 0.22, 1.35);
        this.footL  = makePart(x - 0.02 + 0.05 * direction, y - 1.22, 0.125, 0.035, 1.7, 2.8);

        this.thighR = makePart(x + 0.02, y - 0.56, 0.068, 0.22, 1.65);
        this.shinR  = makePart(x + 0.02, y - 0.98, 0.056, 0.22, 1.35);
        this.footR  = makePart(x + 0.02 + 0.05 * direction, y - 1.22, 0.125, 0.035, 1.7, 2.8);

        this.armUL = makePart(x - 0.03 * direction, y + 0.16, 0.052, 0.19, 0.85);
        this.armLL = makePart(x - 0.03 * direction, y - 0.18, 0.046, 0.18, 0.75);

        const armX = x + 0.08 * direction;
        this.armUR = makePart(armX, y + 0.18, 0.055, 0.19, 0.9);
        this.armLR = makePart(armX + 0.08 * direction, y - 0.06, 0.048, 0.18, 0.8);

        const wristX = armX + 0.14 * direction;
        const wristY = y - 0.20;
        const initSwordAngle = direction > 0 ? -0.58 : 0.58;
        const ux = -Math.sin(initSwordAngle);
        const uy = Math.cos(initSwordAngle);

        this.sword = world.createDynamicBody({
            position: Vec2(wristX + ux * 0.36, wristY + uy * 0.36),
            angle: initSwordAngle,
            bullet: true,
            linearDamping: 0.07,
            angularDamping: 0.18
        });
        this.sword.createFixture(planck.Box(0.028, 0.46), {
            density: 0.55, friction: 0.2, restitution: 0.25,
            filterGroupIndex: groupIndex, filterCategoryBits: swordCat, filterMaskBits: swordMask
        });

        const hipLim   = direction > 0 ? [-0.55, 0.95] : [-0.95, 0.55];
        const kneeLim  = direction > 0 ? [-1.95, 0.02] : [-0.02, 1.95];
        const ankleLim = [-0.42, 0.42];
        const shldLim  = direction > 0 ? [-0.90, 2.30] : [-2.30, 0.90];
        const elbowLim = direction > 0 ? [0.05, 2.15]  : [-2.15, -0.05];
        const wristLim = [-0.65, 0.65];

        this.jointSpecs = [
            { j: this.makeJoint(this.torso, this.thighL, Vec2(x - 0.02, y - 0.34), hipLim[0], hipLim[1], 140), lim: hipLim,   kp: 17, kd: 1.4, maxSpd: 11 },
            { j: this.makeJoint(this.thighL, this.shinL, Vec2(x - 0.02, y - 0.78), kneeLim[0], kneeLim[1], 120), lim: kneeLim,  kp: 19, kd: 1.5, maxSpd: 13 },
            { j: this.makeJoint(this.shinL, this.footL,  Vec2(x - 0.02, y - 1.20), ankleLim[0], ankleLim[1], 80), lim: ankleLim, kp: 20, kd: 1.6, maxSpd: 9 },
            { j: this.makeJoint(this.torso, this.thighR, Vec2(x + 0.02, y - 0.34), hipLim[0], hipLim[1], 140), lim: hipLim,   kp: 17, kd: 1.4, maxSpd: 11 },
            { j: this.makeJoint(this.thighR, this.shinR, Vec2(x + 0.02, y - 0.78), kneeLim[0], kneeLim[1], 120), lim: kneeLim,  kp: 19, kd: 1.5, maxSpd: 13 },
            { j: this.makeJoint(this.shinR, this.footR,  Vec2(x + 0.02, y - 1.20), ankleLim[0], ankleLim[1], 80), lim: ankleLim, kp: 20, kd: 1.6, maxSpd: 9 },
            { j: this.makeJoint(this.torso, this.armUL,  Vec2(x - 0.03 * direction, y + 0.30), shldLim[0], shldLim[1], 65),   lim: shldLim,  kp: 14, kd: 1.2, maxSpd: 9 },
            { j: this.makeJoint(this.armUL, this.armLL,  Vec2(x - 0.03 * direction, y - 0.02), elbowLim[0], elbowLim[1], 55), lim: elbowLim, kp: 15, kd: 1.2, maxSpd: 10 },
            { j: this.makeJoint(this.torso, this.armUR,  Vec2(x + 0.04 * direction, y + 0.30), shldLim[0], shldLim[1], 95),   lim: shldLim,  kp: 18, kd: 1.3, maxSpd: 14 },
            { j: this.makeJoint(this.armUR, this.armLR,  Vec2(armX + 0.04 * direction, y + 0.04), elbowLim[0], elbowLim[1], 85), lim: elbowLim, kp: 18, kd: 1.3, maxSpd: 14 },
            { j: this.makeJoint(this.armLR, this.sword,  Vec2(wristX, wristY), wristLim[0], wristLim[1], 85), lim: wristLim, kp: 20, kd: 1.4, maxSpd: 14 }
        ];
    }

    makeJoint(bodyA, bodyB, anchor, lower, upper, maxTorque) {
        return this.world.createJoint(planck.RevoluteJoint({
            enableLimit: true, lowerAngle: lower, upperAngle: upper, enableMotor: true, maxMotorTorque: maxTorque
        }, bodyA, bodyB, anchor));
    }

    getSwordEndpoints() {
        const sp = this.sword.getPosition();
        const sa = this.sword.getAngle();
        const ux = -Math.sin(sa);
        const uy = Math.cos(sa);
        return {
            hiltX: sp.x - ux * 0.46, hiltY: sp.y - uy * 0.46,
            guardX: sp.x - ux * 0.32, guardY: sp.y - uy * 0.32,
            tipX: sp.x + ux * 0.46, tipY: sp.y + uy * 0.46,
            midX: sp.x + ux * 0.10, midY: sp.y + uy * 0.10
        };
    }

    scanTerrain(terrainSampler) {
        const px = this.torso.getPosition().x;
        const py = this.torso.getPosition().y;
        return [0.45, 0.95, 1.55, 2.25, 3.0].map(dist => clamp((terrainSampler(px + dist * this.dir) - (py - 1.2)) / 2.0, -2, 2));
    }

    buildInputs(context) {
        const pos = this.torso.getPosition();
        const vel = this.torso.getLinearVelocity();
        const headY = this.head.getPosition().y;
        const groundY = context.terrainSampler(pos.x);
        const sw = this.getSwordEndpoints();
        const footLOnGround = this.footL.getContactList() !== null ? 1 : 0;
        const footROnGround = this.footR.getContactList() !== null ? 1 : 0;
        const oppSw = context.oppSword || sw;
        const radar = this.scanTerrain(context.terrainSampler);

        const inputs = [
            (pos.y - groundY) / 2.0, this.torso.getAngle() / Math.PI, this.torso.getAngularVelocity() / 5.0,
            (vel.x * this.dir) / 5.0, vel.y / 5.0, (headY - groundY) / 2.2,
            footLOnGround, footROnGround,
            Math.sin(this.gaitPhase), Math.cos(this.gaitPhase),
            Math.sin(this.gaitPhase + Math.PI), Math.cos(this.gaitPhase + Math.PI),
            ((this.footL.getPosition().x - pos.x) * this.dir) / 1.0,
            ((this.footR.getPosition().x - pos.x) * this.dir) / 1.0,
            (this.footL.getPosition().y - groundY) / 1.0,
            (this.footR.getPosition().y - groundY) / 1.0,
            ((context.targetPos.x - pos.x) * this.dir) / 8.0,
            (context.targetPos.y - pos.y) / 3.0,
            (context.targetVel.x * this.dir) / 5.0,
            ((sw.tipX - context.targetPos.x) * this.dir) / 4.0,
            (sw.tipY - context.targetPos.y) / 3.0,
            this.sword.getAngularVelocity() / 10.0,
            ((oppSw.tipX - pos.x) * this.dir) / 4.0,
            (oppSw.tipY - pos.y) / 3.0,
            this.parryWindow > 0 ? 1 : 0,
            this.hp / 100, context.oppHp / 100,
            ...radar
        ];

        for (const spec of this.jointSpecs) {
            inputs.push(spec.j.getJointAngle() / Math.PI, spec.j.getJointSpeed() / 8.0);
        }
        return { inputs, radar, footLOnGround, footROnGround };
    }

    thinkAndAct(context, step, imitationWeight) {
        if (this.hitCooldown > 0) this.hitCooldown--;
        if (this.parryWindow > 0) this.parryWindow--;

        const pos = this.torso.getPosition();
        const vel = this.torso.getLinearVelocity();
        const headY = this.head.getPosition().y;
        const groundY = context.terrainSampler(pos.x);

        if (this.fallen || pos.y < -1.5 || (headY - groundY) < 1.0) {
            if (!this.fallen) {
                this.fallen = true;
                this.fitness -= 40;
                this.jointSpecs.forEach(s => s.j.enableMotor(false));
            }
            this.slashEnergy = 0;
            return;
        }

        this.gaitPhase += 0.18;
        const { inputs, radar, footLOnGround, footROnGround } = this.buildInputs(context);
        const nnOut = this.brain.predict(inputs);
        const distToTarget = Math.abs(context.targetPos.x - pos.x);
        const teacherOut = ProceduralTeacher.computeTeacherAction({
            mode: context.mode, distToTarget, radar, phase: this.gaitPhase,
            step, parryWindow: this.parryWindow, torsoLean: this.torso.getAngle() * this.dir
        });

        if (imitationWeight > 0.05 && Math.random() < 0.30) {
            this.brain.trainSupervised(inputs, teacherOut, 0.003 * imitationWeight);
        }

        const blended = nnOut.map((v, i) => clamp(v * (1 - imitationWeight) + teacherOut[i] * imitationWeight, -1, 1));
        const gaitDrive = blended[11];
        const sinL = Math.sin(this.gaitPhase), sinR = Math.sin(this.gaitPhase + Math.PI);
        const balanceCorr = clamp(this.torso.getAngle() * this.dir * 0.85, -0.45, 0.45);

        const canonicalCmds = [
            clamp(gaitDrive * 0.55 * sinL * 0.4 + blended[0] * 0.6 + balanceCorr, -1, 1),
            clamp(Math.abs(gaitDrive) * (sinL * gaitDrive > 0 ? -0.75 * Math.abs(sinL) : 0.55) * 0.4 + blended[1] * 0.6, -1, 1),
            clamp(blended[2] * 0.65 - balanceCorr * 0.7, -1, 1),
            clamp(gaitDrive * 0.55 * sinR * 0.4 + blended[3] * 0.6 + balanceCorr, -1, 1),
            clamp(Math.abs(gaitDrive) * (sinR * gaitDrive > 0 ? -0.75 * Math.abs(sinR) : 0.55) * 0.4 + blended[4] * 0.6, -1, 1),
            clamp(blended[5] * 0.65 - balanceCorr * 0.7, -1, 1),
            clamp(blended[6], -1, 1), clamp(blended[7], -1, 1),
            clamp(blended[8], -1, 1), clamp(blended[9], -1, 1), clamp(blended[10], -1, 1)
        ];

        for (let i = 0; i < this.jointSpecs.length; i++) {
            const spec = this.jointSpecs[i];
            const normTarget = canonicalCmds[i] * this.dir;
            const mid = (spec.lim[0] + spec.lim[1]) * 0.5;
            const half = (spec.lim[1] - spec.lim[0]) * 0.5;
            const targetAngle = mid + normTarget * half;
            const motorVel = clamp((targetAngle - spec.j.getJointAngle()) * spec.kp - spec.j.getJointSpeed() * spec.kd, -spec.maxSpd, spec.maxSpd);
            spec.j.setMotorSpeed(motorVel);
        }

        this.slashEnergy = clamp(this.sword.getLinearVelocity().length() / 10, 0, 1);

        const heightAboveGround = headY - groundY;
        const forwardVel = vel.x * this.dir;
        this.fitness += heightAboveGround >= 1.50 ? 0.25 : -(1.50 - heightAboveGround) * 0.65;
        this.fitness -= Math.abs(this.torso.getAngle()) * 0.12;

        if (footLOnGround === 1 && footROnGround === 0) {
            if (this.lastSupportFoot === 'R' && forwardVel > 0.25) this.fitness += 4.5;
            this.lastSupportFoot = 'L';
            this.doubleStanceFrames = 0;
        } else if (footROnGround === 1 && footLOnGround === 0) {
            if (this.lastSupportFoot === 'L' && forwardVel > 0.25) this.fitness += 4.5;
            this.lastSupportFoot = 'R';
            this.doubleStanceFrames = 0;
        } else if (footLOnGround === 1 && footROnGround === 1) {
            this.doubleStanceFrames++;
            if (this.doubleStanceFrames > 20 && Math.abs(forwardVel) > 0.2) this.fitness -= 0.30;
        }

        const progress = (pos.x - this.startX) * this.dir;
        if (progress > this.maxReachedX) {
            this.fitness += (progress - this.maxReachedX) * 25.0;
            this.maxReachedX = progress;
        }
        this.fitness += Math.max(0, forwardVel) * 0.50;
        if (footLOnGround === 0 && footROnGround === 0 && pos.y > groundY + 1.38) {
            this.fitness += 0.35;
        }
    }
}

const INPUT_SIZE = 54;
const ARCH = [INPUT_SIZE, 72, 48, 32, 12];

function loadBrainFile(filePath, label) {
    if (fs.existsSync(filePath)) {
        try {
            const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
            if (data.pop?.[0]?.sizes?.[0] === INPUT_SIZE) {
                console.log(`[${label}] Nap nao (54 input) tu ${filePath} (Gen ${data.generation})`);
                const pop = data.pop.map(b => new DeepNeuralNetwork(b.sizes, b));
                while (pop.length < ARENA_COUNT) {
                    pop.push(DeepNeuralNetwork.crossoverAndMutate(pop[0], pop[Math.min(1, pop.length - 1)], 0.12, 0.18));
                }
                return {
                    generation: data.generation || 1,
                    pop: pop.slice(0, ARENA_COUNT),
                    hof: (data.hof || []).map(b => new DeepNeuralNetwork(b.sizes, b)),
                    stats: data.stats || []
                };
            } else {
                console.log(`[${label}] File ${filePath} khong khop INPUT_SIZE=54 -> khoi tao moi chuan kien truc 54.`);
            }
        } catch (_) {}
    }
    return { generation: 1, pop: Array.from({ length: ARENA_COUNT }, () => new DeepNeuralNetwork(ARCH)), hof: [], stats: [] };
}

let stateAlpha = loadBrainFile(ALPHA_BRAIN_FILE, 'Alpha');
let stateOmega = loadBrainFile(OMEGA_BRAIN_FILE, 'Omega');

function saveBrains() {
    const dump = (st) => JSON.stringify({
        generation: st.generation,
        pop: st.pop.map(b => b.exportData()),
        hof: st.hof.map(b => b.exportData()),
        stats: st.stats
    });
    fs.writeFileSync(ALPHA_BRAIN_FILE, dump(stateAlpha));
    fs.writeFileSync(OMEGA_BRAIN_FILE, dump(stateOmega));
}

function buildLocomotionWorld(mode, brainA, brainO) {
    const world = planck.World({ gravity: Vec2(0, -15.5) });
    const ground = world.createBody();
    const addBox = (cx, cy, hw, hh, friction = 2.4) => ground.createFixture(planck.Box(hw, hh, Vec2(cx, cy), 0), { friction, filterCategoryBits: CAT_ENV, filterMaskBits: 0xFFFF });
    const addSlope = (x1, y1, x2, y2, friction = 2.4) => ground.createFixture(planck.Edge(Vec2(x1, y1), Vec2(x2, y2)), { friction, filterCategoryBits: CAT_ENV, filterMaskBits: 0xFFFF });

    addBox(-8.2, 3.5, 0.2, 4.0);
    addBox(8.2, 3.5, 0.2, 4.0);

    let terrainSampler = () => 0;

    if (mode === 'walk_jump') {
        addBox(-5.5, -0.5, 2.6, 0.5, 2.5);
        addSlope(-2.9, 0, -1.2, 0.5, 2.5);
        addSlope(-1.2, 0.5, 0.6, 0, 2.5);
        addBox(4.3, -0.5, 3.8, 0.5, 2.5);
        addBox(1.9, 0.24, 0.24, 0.24, 1.8);
        addBox(4.4, 0.32, 0.26, 0.32, 1.8);
        terrainSampler = (x) => {
            if (x >= -2.9 && x <= -1.2) return ((x + 2.9) / 1.7) * 0.5;
            if (x > -1.2 && x <= 0.6) return 0.5 - ((x + 1.2) / 1.8) * 0.5;
            if (Math.abs(x - 1.9) < 0.32) return 0.48;
            if (Math.abs(x - 4.4) < 0.35) return 0.64;
            return 0;
        };
    } else {
        const platforms = [
            { cx: -5.4, cy: -0.3, hw: 1.6, hh: 0.3 },
            { cx: -2.4, cy: 0.12, hw: 1.05, hh: 0.3 },
            { cx: 0.3,  cy: 0.48, hw: 1.05, hh: 0.3 },
            { cx: 3.1,  cy: 0.22, hw: 1.1, hh: 0.3 },
            { cx: 6.0,  cy: 0.58, hw: 1.5, hh: 0.3 }
        ];
        platforms.forEach(p => addBox(p.cx, p.cy, p.hw, p.hh, 2.5));
        terrainSampler = (x) => {
            for (const p of platforms) if (x >= p.cx - p.hw && x <= p.cx + p.hw) return p.cy + p.hh;
            return -4.0;
        };
    }

    return {
        world,
        mode,
        terrainSampler,
        alpha: new Stickman(world, -6.2, 1.38, 1, brainA, true),
        omega: new Stickman(world, -5.2, 1.38, 1, brainO, false)
    };
}

function evolveSingleBrain(state, scores) {
    const ranked = state.pop.map((brain, idx) => ({ brain, score: scores[idx] })).sort((a, b) => b.score - a.score);
    if (state.generation % 3 === 0) {
        state.hof.push(new DeepNeuralNetwork(ARCH, ranked[0].brain.exportData()));
        if (state.hof.length > 10) state.hof.shift();
    }
    const nextGen = [
        new DeepNeuralNetwork(ARCH, ranked[0].brain.exportData()),
        new DeepNeuralNetwork(ARCH, ranked[1].brain.exportData())
    ];
    for (let k = 0; k < 7; k++) {
        const [p, n] = DeepNeuralNetwork.antitheticPair(ranked[k % 4].brain, k < 3 ? 0.09 : 0.20);
        nextGen.push(p, n);
    }
    while (nextGen.length < ARENA_COUNT) {
        nextGen.push(DeepNeuralNetwork.crossoverAndMutate(
            ranked[Math.floor(Math.random() * 4)].brain,
            ranked[Math.floor(Math.random() * 5)].brain,
            0.12, 0.18
        ));
    }
    state.stats.push({ gen: state.generation, score: Number(ranked[0].score.toFixed(1)) });
    if (state.stats.length > 40) state.stats.shift();
    state.pop = nextGen;
    state.generation++;
    return ranked[0].score;
}

if (PRETRAIN_STEPS > 0 && stateAlpha.generation === 1 && stateOmega.generation === 1) {
    for (let it = 0; it < PRETRAIN_STEPS; it++) {
        const phase = Math.random() * Math.PI * 2;
        const radar = [
            Math.random() < 0.25 ? 0.25 : 0,
            Math.random() < 0.25 ? (Math.random() < 0.5 ? 0.35 : -0.75) : 0,
            0, 0, 0
        ];
        const targetOut = ProceduralTeacher.computeTeacherAction({
            mode: 'walk_jump', distToTarget: 4.0, radar, phase, step: it, parryWindow: 0, torsoLean: 0
        });
        const fakeInput = new Array(INPUT_SIZE).fill(0);
        fakeInput[0] = 0.7; fakeInput[5] = 0.72;
        fakeInput[8] = Math.sin(phase); fakeInput[9] = Math.cos(phase);
        fakeInput[10] = Math.sin(phase + Math.PI); fakeInput[11] = Math.cos(phase + Math.PI);
        fakeInput[25] = 1; fakeInput[26] = 1;
        for (let r = 0; r < 5; r++) fakeInput[27 + r] = radar[r];

        stateAlpha.pop[0].trainSupervised(fakeInput, targetOut, 0.008);
        stateOmega.pop[0].trainSupervised(fakeInput, targetOut, 0.008);
    }
    for (let i = 1; i < ARENA_COUNT; i++) {
        stateAlpha.pop[i] = DeepNeuralNetwork.crossoverAndMutate(stateAlpha.pop[0], stateAlpha.pop[0], 0.15, 0.08);
        stateOmega.pop[i] = DeepNeuralNetwork.crossoverAndMutate(stateOmega.pop[0], stateOmega.pop[0], 0.15, 0.08);
    }
}

const startGen = stateAlpha.generation;
const t0 = Date.now();
const deadline = t0 + MAX_RUNTIME_MS;

console.log(`Bat dau ca (vat ly chuan 54 input) tu Gen ${startGen}, tu ngat sau ${MAX_RUNTIME_HOURS}h...`);

for (let g = 0; g < TARGET_GENS; g++) {
    if (Date.now() >= deadline) {
        console.log(`Cham moc ${MAX_RUNTIME_HOURS}h -> tu ngat luu nao!`);
        break;
    }

    const decay = Math.min(1, (stateAlpha.generation - 1) / 80);
    const curImitation = Math.max(IMITATION_MIN, IMITATION_START * (1 - decay) + IMITATION_MIN * decay);
    const mode = LOCOMOTION_MODE === 'mixed' ? (g % 2 === 0 ? 'walk_jump' : 'parkour') : LOCOMOTION_MODE;

    const arenas = Array.from({ length: ARENA_COUNT }, (_, i) =>
        buildLocomotionWorld(mode, stateAlpha.pop[i], stateOmega.pop[i])
    );

    for (let step = 0; step < EPISODE_STEPS; step++) {
        for (const a of arenas) {
            const ctxA = {
                mode: a.mode,
                terrainSampler: a.terrainSampler,
                targetPos: a.omega.torso.getPosition(),
                targetVel: a.omega.torso.getLinearVelocity(),
                oppSword: a.omega.getSwordEndpoints(),
                oppHp: a.omega.hp
            };
            const ctxO = {
                mode: a.mode,
                terrainSampler: a.terrainSampler,
                targetPos: a.alpha.torso.getPosition(),
                targetVel: a.alpha.torso.getLinearVelocity(),
                oppSword: a.alpha.getSwordEndpoints(),
                oppHp: a.alpha.hp
            };
            a.alpha.thinkAndAct(ctxA, step, curImitation);
            a.omega.thinkAndAct(ctxO, step, curImitation);
            a.world.step(1 / 60, 10, 5);
        }
    }

    const bestA = evolveSingleBrain(stateAlpha, arenas.map(a => a.alpha.fitness));
    const bestO = evolveSingleBrain(stateOmega, arenas.map(a => a.omega.fitness));

    if ((g + 1) % 10 === 0 || g === TARGET_GENS - 1 || Date.now() >= deadline) {
        saveBrains();
        const elapsedMin = ((Date.now() - t0) / 60000).toFixed(1);
        console.log(`[${mode}] Gen ${stateAlpha.generation} | Alpha: ${bestA.toFixed(1)} | Omega: ${bestO.toFixed(1)} | im=${curImitation.toFixed(2)} | ${elapsedMin}m`);
    }
}

saveBrains();
console.log(`Xong ca (${startGen} -> ${stateAlpha.generation})!`);
